"""Selective filmstrip synchronisation and bounded, conflict-safe cross-photo undo."""
from __future__ import annotations

import copy
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QCheckBox, QDialog, QDialogButtonBox, QGridLayout, QHBoxLayout,
                               QLabel, QPushButton, QVBoxLayout)

from . import host, i18n, model
from .i18n import tr, N_

# The camera profile, sampled WB, framing, retouching and masks always belong to the target.
GROUPS = {
    'exposure': (N_('曝光 EV'), ('exposure',)),
    'tone': (N_('对比度与明暗'), ('contrast', 'shadows', 'highlights', 'blacks', 'whites')),
    'balance': (N_('白平衡微调'), ('temperature', 'tint')),
    'color': (N_('饱和度与自然饱和度'), ('saturation', 'vibrance', 'monochrome')),
    'hsl': (N_('色彩混合器'), ('hsl',)),
    'grading': (N_('色彩分级'), ('grading',)),
    'curves': (N_('曲线'), ('curves', 'curve_mode', 'tone_curve')),
    'lut': ('LUT', ('lut',)),
    'effects': (N_('效果'), ('effects',)),
    'texture': (N_('质感'), ('clarity', 'texture', 'dehaze')),
    'detail': (N_('锐化与降噪'), ('sharpness', 'denoise', 'color_noise')),
    'lens': (N_('镜头校正'), ('lens',)),
    'process': (N_('处理版本'), ('process',)),
}
STYLE = frozenset(('color', 'hsl', 'grading', 'curves', 'lut', 'effects'))


def selected_look(edits, groups):
    """Copy only requested values, including neutral ones. A partial sync never upgrades a photo."""
    keys = {key for group in groups for key in GROUPS[group][1]}
    values = {key: copy.deepcopy(edits[key]) for key in keys if key in model.LOOK_KEYS or key == 'process'}
    adjustments = {key: edits['adjustments'][key] for key in keys if key in edits['adjustments']}
    lens = {key: edits['lens'][key] for key in ('enabled', 'distortion', 'vignetting', 'chromatic')} if 'lens' in keys else {}

    def apply(base):
        result = copy.deepcopy(base)
        result.update(copy.deepcopy(values))
        result['adjustments'].update(adjustments)
        result['lens'].update(lens)
        return result
    return apply


class SyncDialog(QDialog):
    def __init__(self, window, count):
        super().__init__(window)
        self.setWindowTitle(tr('同步设置'))
        self.setMinimumWidth(410)
        layout = QVBoxLayout(self)
        layout.setSpacing(14)
        title = QLabel(tr('同步到 {count} 张照片', count=count))
        title.setObjectName('section')
        layout.addWidget(title)
        source = QLabel(Path(window.source_path).name)
        source.setTextFormat(Qt.TextFormat.PlainText)
        source.setWordWrap(True)
        layout.addWidget(source)
        grid = QGridLayout()
        grid.setHorizontalSpacing(22)
        grid.setVerticalSpacing(10)
        self.checks = {}
        for i, (key, (name, _)) in enumerate(GROUPS.items()):
            box = QCheckBox(tr(name))
            self.checks[key] = box
            grid.addWidget(box, i // 2, i % 2)
        layout.addLayout(grid)
        hint = QLabel(tr('保留各自的裁切、蒙版、人像和修复。白平衡只同步冷暖与色调。'))
        hint.setWordWrap(True)
        hint.setObjectName('subtle')
        layout.addWidget(hint)
        actions = QHBoxLayout()
        for name, selected in ((tr('仅同步风格'), STYLE), (tr('全选'), GROUPS), (tr('清空'), ())):
            button = QPushButton(name)
            button.clicked.connect(lambda checked=False, fields=selected: self.select(fields))
            actions.addWidget(button)
        actions.addStretch()
        layout.addLayout(actions)
        self.remember = QCheckBox(tr('记住选择'))
        layout.addWidget(self.remember)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel)
        self.ok = buttons.addButton(tr('同步设置'), QDialogButtonBox.ButtonRole.AcceptRole)
        self.ok.setObjectName('primary')
        self.ok.setDefault(True)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        for box in self.checks.values():
            box.toggled.connect(self.refresh)
        previous = set(i18n.setting('sync_groups', '').split(',')) & GROUPS.keys()
        self.remember.setChecked(bool(previous))
        self.select(previous or STYLE)

    def select(self, fields):
        for key, box in self.checks.items():
            box.setChecked(key in fields)
        self.refresh()

    def groups(self):
        return {key for key, box in self.checks.items() if box.isChecked()}

    def refresh(self):
        self.ok.setEnabled(bool(self.groups()))


class BatchMixin:
    def init_batches(self):
        self.batch_number = 0
        self.batch_undo = []
        self.batch_redo = []
        self.batch_focus = None

    def build_batch_menu(self, menu):
        self.undo_group = menu.addAction(tr('撤销批量调整'), lambda: self.step_batch(-1))
        self.redo_group = menu.addAction(tr('重做批量调整'), lambda: self.step_batch(1))
        self.undo_group.setShortcut('Ctrl+Alt+Z')
        self.redo_group.setShortcut('Ctrl+Alt+Shift+Z')
        self.update_batch_actions()

    def update_batch_actions(self):
        if hasattr(self, 'undo_group'):
            self.undo_group.setEnabled(bool(self.batch_undo) and not self.work.busy())
            self.redo_group.setEnabled(bool(self.batch_redo) and not self.work.busy())

    def choose_sync(self):
        targets = [p for p in self.selected_paths() if p != self.source_path]
        if not targets or self.work.busy() or self.source is None:
            return
        dialog = SyncDialog(self, len(targets))
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        groups = dialog.groups()
        try:
            i18n.save_setting('sync_groups', ','.join(sorted(groups)) if dialog.remember.isChecked() else '')
        except OSError as error:
            self.error(str(error))
        self.sync_look(groups)

    def sync_look(self, groups=None):
        # Diagnostics and older callers retain the previous full sync without opening a dialog.
        if self.source is None or self.work.busy():
            return 0
        apply = selected_look(self.edits, GROUPS if groups is None else groups)
        return self.apply_batch(apply, tr('同步设置'), skip_source=True)

    def apply_batch(self, apply, label, skip_source=False):
        if self.work.busy():
            return 0
        self.commit()
        self.stash_document()
        updates = {}
        for path in self.selected_paths():
            if skip_source and path == self.source_path:
                continue
            before = self.documents[path]['edits']
            after = apply(before)
            if before != after:
                updates[path] = after
        if not updates:
            self.statusBar().showMessage(tr('没有需要更改的设置。'), 3000)
            return 0
        self.batch_number += 1
        for path, edits in updates.items():
            doc = self.documents[path]
            history = doc.get('history')
            if history is None:
                history = doc['history'] = model.History(doc['edits'])
            history.push(doc['edits'])
            history.push(edits, label, batch=self.batch_number)
            doc['edits'] = edits
        self.batch_undo.append((self.batch_number, tuple(updates)))
        self.batch_undo = self.batch_undo[-30:]
        self.batch_redo.clear()
        self.refresh_batch(updates)
        self.batch_focus = self.source_path
        self.statusBar().showMessage(tr('已调整 {count} 张照片 · {key} 撤销', count=len(updates),
                                       key=host.keys('Ctrl+Z')), 6000)
        return len(updates)

    def refresh_batch(self, paths):
        from .library import dirty
        paths = set(paths)
        if self.source_path in paths:
            document = self.documents[self.source_path]
            self.history = copy.deepcopy(document['history'])
            self.restore_history(copy.deepcopy(document['edits']))
        for i in range(self.filmstrip.count()):
            item = self.filmstrip.item(i)
            path = item.data(Qt.ItemDataRole.UserRole)
            if path in paths:
                item.setText(Path(path).name + (' •' if dirty(self.documents[path]) else ''))
        self.update_batch_actions()

    def step_batch(self, delta):
        """Preflight all members. Never overwrite newer edits or restore a different document."""
        source, dest = (self.batch_undo, self.batch_redo) if delta < 0 else (self.batch_redo, self.batch_undo)
        if not source or self.work.busy():
            return False
        self.commit()
        self.stash_document()
        token, paths = source[-1]
        for path in paths:
            doc = self.documents.get(path)
            h = doc.get('history') if doc else None
            i = h.index + (1 if delta > 0 else 0) if h else 0
            if not (h and 0 < i < len(h.items) and h.batches[i] == token and h.items[h.index] == doc['edits']):
                self.statusBar().showMessage(tr('部分照片已移除或另有编辑，本次批量操作未执行。'), 6000)
                return False
        for path in paths:
            doc = self.documents[path]
            doc['edits'] = doc['history'].move(delta)
        dest.append(source.pop())
        self.refresh_batch(paths)
        self.batch_focus = self.source_path
        self.statusBar().showMessage(tr('已撤销 {count} 张照片的调整', count=len(paths)) if delta < 0 else
                                     tr('已重做 {count} 张照片的调整', count=len(paths)), 4000)
        return True
