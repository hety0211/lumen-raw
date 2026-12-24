"""Interaction, import isolation and group history in the desktop editor."""
import copy
import threading

import numpy as np
from PIL import Image
import pytest
from PySide6.QtCore import QPointF
from PySide6.QtWidgets import QDialog, QMessageBox

from test_ui import app, wait_until, window
from lumen import engine, i18n, model
from lumen.app import MainWindow
from lumen.batch_edits import GROUPS, STYLE, SyncDialog, selected_look
from lumen.interaction import Draft, SIZES
from lumen.library import dirty


def settled(w):
    wait_until(lambda: not (w.loading or w.jobs or w.timer.isActive() or w.render_running), timeout=30)


def add_targets(w, tmp_path):
    paths = []
    for index in range(2):
        path = tmp_path / f'组图{index}.png'
        Image.new('RGB', (300 + index, 185), '#619ee0').save(path)
        paths.append(str(path.resolve()))
    w.add_documents(paths)
    for i in range(w.filmstrip.count()):
        w.filmstrip.item(i).setSelected(True)
    return paths


def test_empty_editor_resets_on_success_not_on_failure(app, tmp_path, monkeypatch):
    monkeypatch.setattr(QMessageBox, 'warning', lambda *args: None)
    w = MainWindow()
    w.show()
    w.controls['exposure'].slider.setValue(25)
    w.controls['saturation'].slider.setValue(30)
    w.show_tab('masks')
    w.add_mask('brush')
    w.local_controls['exposure'].spin.setValue(1.5)
    w.invert_check.setChecked(True)
    w.erase_check.setChecked(True)
    w.brush_size.spin.setValue(19)
    w.object_button.setChecked(True)
    assert w.selected_mask()['invert'] and w.edits['adjustments']['exposure'] == 1.25
    assert not w.documents and len(w.history.items) == 1
    w.open_path(str(tmp_path / 'not-found.png'))
    settled(w)
    assert w.source is None and len(w.edits['masks']) == 1
    path = tmp_path / '实际导入.png'
    Image.new('RGB', (400, 300), '#71bc09').save(path)
    w.import_paths([str(path)])
    settled(w)
    assert not w.edits['masks'] and not w.object_button.isChecked() and not w.erase_check.isChecked()
    assert w.current_mask == -1 and w.canvas.tool == 'view'
    assert w.edits['adjustments'] == model.adjustments() and w.controls['exposure'].spin.value() == 0
    assert w.brush_size.spin.value() == 9 and w.local_controls['exposure'].spin.value() == 0
    assert w.edits == w.saved_edits and not dirty(w.documents[w.source_path])
    assert len(w.history.items) == 1 and not w.timer.isActive()
    w.close()


def test_empty_import_respects_existing_project(app, tmp_path):
    p = tmp_path / 's.jpg'
    Image.new('RGB', (300, 240), '#8e6142').save(p)
    edits = model.recipe()
    edits['adjustments']['exposure'] = -.35
    edits['masks'] = [model.new_mask('linear', 1)]
    project = tmp_path / 'saved.lumen'
    model.save_project(str(project), str(p), edits, [])
    w = MainWindow()
    w.controls['exposure'].spin.setValue(2)
    w.add_mask('brush')
    w.open_path(str(project))
    settled(w)
    assert w.edits['adjustments']['exposure'] == -.35
    assert [m['kind'] for m in w.edits['masks']] == ['linear']
    assert len(w.history.items) == 1 and w.edits == w.saved_edits
    w.close()


@pytest.mark.parametrize('key', ['exposure', 'temperature', 'saturation'])
def test_live_preview_does_not_replace_canonical_pixels(window, key):
    w = window
    settled(w)
    before = w.rendered
    base_id = w.canvas.image.cacheKey()
    slider = w.controls[key].slider
    slider.setSliderDown(True)
    slider.setValue(10)
    wait_until(lambda: w.canvas.draft is not None)
    frame = w.canvas.draft[0].cacheKey()
    for val in range(11, 26):
        slider.setValue(val)
        assert len(w.queued_jobs) <= 1
    wait_until(lambda: w.canvas.draft[0].cacheKey() != frame)
    assert w.live.busy and w.live.active and not w.timer.isActive()
    assert w.rendered is before and w.canvas.image.cacheKey() == base_id
    assert len(w.history.items) == 1
    slider.setSliderDown(False)
    settled(w)
    assert w.live.active is None and w.canvas.draft is None and len(w.history.items) == 2
    expected = engine.process(w.source, w.edits, w.backend, apply_crop=False)
    np.testing.assert_array_equal(w.rendered, expected)
    w.undo(-1)
    assert w.edits['adjustments'][key] == 0
    settled(w)


def test_late_draft_cannot_replace_new_photo(window, tmp_path, monkeypatch):
    w = window
    settled(w)
    started, release = threading.Event(), threading.Event()
    real = Draft.draw
    def delayed(self, *args):
        started.set()
        release.wait(4)
        return real(self, *args)
    monkeypatch.setattr(Draft, 'draw', delayed)
    original = w.source_path
    other = tmp_path / 'second.jpg'
    Image.new('RGB', (310, 220), '#123456').save(other)
    slider = w.controls['exposure'].slider
    slider.setSliderDown(True)
    slider.setValue(14)
    wait_until(started.is_set)
    w.open_path(str(other))
    slider.setSliderDown(False)
    release.set()
    settled(w)
    assert w.canvas.draft is None and w.canvas.image.width() == 310
    w.documents[original]['saved_edits'] = copy.deepcopy(w.documents[original]['edits'])
    assert w.edits['adjustments']['exposure'] == 0


def test_selective_sync_preserves_local_work_and_group_undo(window, tmp_path):
    w = window
    a, b = add_targets(w, tmp_path)
    initial = {}
    for path, ev in ((a, -.3), (b, 1.0)):
        rec = w.documents[path]['edits']
        rec['adjustments'].update(exposure=ev, temperature=-8, sharpness=33)
        rec['crop'] = [.1, .2, .7, .8]
        rec['masks'] = [model.new_mask('radial', 1)]
        rec['process'] = 1
        initial[path] = copy.deepcopy(rec)
    w.controls['exposure'].spin.setValue(.7)
    w.edits['hsl'][4][1] = 22
    w.commit()
    ref = copy.deepcopy(w.edits)
    assert w.sync_look({'hsl'}) == 2
    assert w.sync_look({'hsl'}) == 0
    for path in (a, b):
        assert w.documents[path]['edits'] == dict(initial[path], hsl=w.edits['hsl'])
    assert len(w.batch_undo) == 1
    w.undo(-1)
    assert all(w.documents[p]['edits'] == initial[p] for p in (a,b)) and w.edits == ref
    w.undo(1)
    assert w.documents[b]['edits']['hsl'][4][1] == 22
    w.open_path(b)
    settled(w)
    assert w.step_batch(-1)
    assert w.edits['adjustments']['exposure'] == 1. and w.edits['hsl'][4][1] == 0
    assert w.step_batch(1) and w.edits['hsl'][4][1] == 22
    w.controls['exposure'].spin.setValue(1.55)
    w.commit()
    assert not w.step_batch(-1)
    assert w.documents[a]['edits']['hsl'][4][1] == 22 and w.edits['adjustments']['exposure'] == 1.55
    settled(w)
    for doc in w.documents.values():
        doc['saved_edits'] = copy.deepcopy(doc['edits'])


def test_style_selection_and_dialog(window, tmp_path, monkeypatch):
    w = window
    a,b = add_targets(w, tmp_path)
    w.controls['exposure'].spin.setValue(.8)
    w.controls['saturation'].spin.setValue(27)
    def choose(dialog):
        assert isinstance(dialog, SyncDialog)
        dialog.select([])
        assert not dialog.ok.isEnabled()
        dialog.select(STYLE)
        assert dialog.ok.isEnabled()
        return QDialog.DialogCode.Accepted
    monkeypatch.setattr(SyncDialog,'exec',choose)
    w.sync_button.click()
    assert w.documents[a]['edits']['adjustments']['exposure'] == 0
    assert w.documents[b]['edits']['adjustments']['saturation'] == 27
    assert w.step_batch(-1) and not dirty(w.documents[a])
    assert w.sync_look({'exposure'}) == 2 and not w.batch_redo
    assert w.documents[a]['edits']['adjustments']['exposure'] == .8
    w.step_batch(-1)
    settled(w)


def test_batch_preset_current_and_targets(window, tmp_path):
    w = window
    a,b = add_targets(w, tmp_path)
    old = copy.deepcopy(w.edits)
    idx = len(w.presets)
    w.presets.append(dict(name='黑白测试',look=dict(monochrome=True)))
    assert w.apply_preset_to_selection(idx) == 3
    assert w.edits['monochrome'] and w.documents[b]['edits']['monochrome']
    w.undo_group.trigger()
    assert w.edits == old and not dirty(w.documents[a])
    w.redo_group.trigger()
    assert w.edits['monochrome'] and w.documents[b]['edits']['monochrome']
    assert w.step_batch(-1)
    settled(w)


def test_full_groups_and_history_eviction():
    before,source = model.recipe(),model.recipe()
    for key in source['adjustments']:
        source['adjustments'][key]=3
    source['lens']['enabled']=True
    source['process']=1
    before['wb_gain']=[.9,1.,1.1]
    expected = selected_look(source,GROUPS)(before)
    assert expected['adjustments']==source['adjustments']
    assert expected['lens']['enabled'] and expected['process']==1
    assert expected['wb_gain']==before['wb_gain']
    h=model.History(before)
    for step in range(120):
        source['adjustments']['contrast']=step
        h.push(source,'group',batch=step+1)
    assert len(h.batches)==len(h.items)==len(h.labels)==h.LIMIT
    h.move(-2)
    h.push(before)
    assert h.batches[-1] is None and h.batches[-2]==118


def test_adaptive_size_and_cpu_isolation():
    src=np.zeros((540,800,3),np.float32)
    draft=Draft(src,model.recipe(),'auto',False,4)
    start=draft.index
    for _ in range(6):draft.feedback(.12)
    assert draft.index<start
    for _ in range(28):draft.feedback(.004)
    assert draft.index>start
    masked = model.recipe()
    masked['masks'] = [model.new_mask('radial', 1)]
    for mode, edge in [('fast', 224), ('auto', 256), ('quality', 384)]:
        slow = Draft(src, masked, mode, True, 2)
        for _ in range(40):
            slow.feedback(.12)
        assert SIZES[slow.index] == edge
    with engine.interactive_strips():
        assert engine._interactive.active
        flags=[]
        t=threading.Thread(target=lambda:flags.append(getattr(engine._interactive,'active',False)))
        t.start()
        t.join()
        assert flags==[False]
    assert not engine._interactive.active


def test_zoomed_preview_only_draws_viewport_and_discards_on_pan(window):
    w = window
    settled(w)
    w.canvas.zoom_by(3., QPointF(w.canvas.width()/2, w.canvas.height()/2))
    slider = w.controls['exposure'].slider
    slider.setSliderDown(True)
    slider.setValue(7)
    wait_until(lambda: w.canvas.draft is not None)
    image, _, region = w.canvas.draft
    assert region and 0 < region[2] < 1 and image.width() < w.canvas.image.width()
    w.canvas.offset += QPointF(-25., 0.)
    w.canvas.viewport_changed.emit()
    assert w.canvas.draft is None
    slider.setSliderDown(False)
    settled(w)
    np.testing.assert_array_equal(w.rendered,engine.process(w.source,w.edits,w.backend,apply_crop=False))


def test_live_failure_keeps_final_render_and_alert_overlay(window,monkeypatch):
    w = window
    settled(w)
    w.highlight_warning.setChecked(True)
    def fail(*args):
        raise RuntimeError('preview unavailable')
    monkeypatch.setattr(Draft,'draw', fail)
    slider = w.controls['exposure'].slider
    slider.setSliderDown(True)
    slider.setValue(8)
    wait_until(lambda: w.live.active.failed)
    slider.setSliderDown(False)
    settled(w)
    assert w.canvas.draft is None and w.canvas.clipping is not None and not w.test_messages
    assert w.edits['adjustments']['exposure']==.4
    np.testing.assert_array_equal(w.rendered,engine.process(w.source,w.edits,w.backend,apply_crop=False))


def test_low_memory_budget_and_saved_preference(window,monkeypatch,tmp_path):
    w = window
    settled(w)
    monkeypatch.setattr('lumen.resolution.constrained',lambda:True)
    second = tmp_path/'low.png'
    Image.new('RGB',(400,240),'white').save(second)
    w.open_path(str(second))
    settled(w)
    assert w.previews.memory_items==2 and w.tiles.max_bytes == 64*2**20
    assert w.render_cache.max_bytes == 96*2**20
    w.live.preference('fast')
    assert i18n.setting('preview_mode')=='fast'
    w.live.preference('auto')
