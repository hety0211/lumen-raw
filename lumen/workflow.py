"""Browseable menus, watermark preferences and exclusive AI task scheduling."""
import os
from pathlib import Path
from PySide6.QtCore import QProcess
from PySide6.QtGui import QActionGroup
from PySide6.QtWidgets import QApplication,QDialog,QMessageBox
from . import i18n, host, theme
from .ai_dialog import EnhancementDialog
from .scheduler import Activity as A
from .watermark_dialog import WatermarkDialog
from .i18n import tr


class WorkflowMixin:
    def generate_image(self, generator, action):
        if not action.isEnabled() or not self.work.can_start(A.LOADING):
            return
        script = Path(generator)
        if not script.is_absolute() or not script.is_file():
            self.statusBar().showMessage(tr('生成图像失败。'))
            return
        process = getattr(self, '_generator_process', None)
        if process is None:
            process = self._generator_process = QProcess(self)
            process.setStandardErrorFile(QProcess.nullDevice())

            def finish(code, status):
                action.setEnabled(True)
                data = bytes(process.readAllStandardOutput()).strip()
                if code == 0 and status == QProcess.ExitStatus.NormalExit:
                    if not data:
                        return
                    try:
                        path = Path(data.decode('utf-8'))
                        if (path.is_absolute() and path.is_file()
                                and path.resolve().parent == Path(process.workingDirectory())
                                and path.suffix.lower() in {'.png', '.jpg', '.jpeg'}):
                            self.import_paths([str(path)])
                            return
                    except (ValueError, OSError):
                        pass
                self.statusBar().showMessage(tr('生成图像失败。'))

            def failed(error):
                if error == QProcess.ProcessError.FailedToStart:
                    finish(-1, None)

            process.errorOccurred.connect(failed)
            process.finished.connect(finish)
        if process.state() != QProcess.ProcessState.NotRunning:
            return
        process.setWorkingDirectory(str(script.resolve().parent))
        action.setEnabled(False)
        process.start('python' if os.name == 'nt' else 'python3',
                      ['-I', '-X', 'utf8', str(script)])

    def build_menus(self):
        menu=self.menuBar()
        file=menu.addMenu(tr('文件'));file.addAction(tr('导入照片…'),self.open_file)
        file.addAction(tr('导入文件夹到图库…')+'\t'+host.keys('Ctrl+Shift+I'),self.import_folder_dialog)
        generator = os.environ.get('LUMEN_IMAGE_GENERATOR')
        if generator:
            action = file.addAction(tr('生成图像…'))
            action.triggered.connect(lambda: self.generate_image(generator, action))
        self.menu_save=file.addAction(tr('保存当前工程'),self.save)
        self.menu_album=file.addAction(tr('保存选片集'),self.save_album)
        self.menu_export=file.addAction(tr('导出成片…'),self.export)
        photo=menu.addMenu(tr('照片'))
        self.build_batch_menu(photo)
        photo.addSeparator()
        photo.addAction(tr('AI 超分辨率…'),lambda:self.open_ai('super'))
        photo.addAction(tr('AI 去杂色…'),lambda:self.open_ai('denoise'))
        photo.addAction(tr('延时摄影视频…'),self.make_timelapse)
        group=photo.addMenu(tr('合成'))
        from .merge import METHODS
        for kind,name in METHODS.items():group.addAction(name+'…',lambda checked=False,key=kind:self.open_merge(key))
        view=menu.addMenu(tr('查看'))
        # 2.0.0: library, develop and culling.
        view.addAction(tr('图库')+'\tG',lambda:self.set_mode('library'))
        view.addAction(tr('显影')+'\tD',lambda:self.set_mode('develop'))
        view.addAction(tr('选片模式')+'\tC',self.start_culling)
        view.addSeparator()
        for i in range(self.tabs.count()):view.addAction(self.tabs.tabText(i),lambda checked=False,index=i:(self.set_mode('develop'),self.tabs.setCurrentIndex(index)))
        view.addSeparator()
        self.live.menu(view)
        self.build_appearance_menu(view)
        self.build_library_menu(menu)
        self.build_language_menu(menu)
        helpmenu=menu.addMenu(tr('帮助'))
        # 2.1.1: checking for updates and the AI models kept apart from the program.
        self.build_update_menu(helpmenu)
        helpmenu.addSeparator()
        helpmenu.addAction(tr('AI 助手接入（MCP）…'),self.open_agent_dialog)
        helpmenu.addAction(tr('命令面板…')+'\t'+host.keys('Ctrl+K'),self.open_palette)
        helpmenu.addAction(tr('支持的 RAW 格式'),lambda:QMessageBox.information(self,tr('RAW 支持'),tr('Sony ARW / SR2 / SRF\nCanon CRW / CR2 / CR3\nNikon NEF / NRW\nFujifilm RAF（含 X-Trans）\nPanasonic RW2 / RAW\nOlympus / OM System ORF\nPentax PEF，Samsung SRW，Leica RWL / DNG\nHasselblad 3FR / FFF，Phase One IIQ，Leaf MOS，Mamiya MEF\nEpson ERF，Minolta MRW，Kodak DCR / KDC\nDNG\n\n具体机型和压缩方式以内置 LibRaw 支持为准。')))

    def build_appearance_menu(self,view):
        """1.8.0: dark or light interface, or as the operating system is set; applies at once."""
        appearance=view.addMenu(tr('外观'))
        group=QActionGroup(self);group.setExclusive(True)
        self.appearance_actions={}
        for value,title in (('system',tr('跟随系统')),('dark',tr('深色')),('light',tr('浅色'))):
            action=appearance.addAction(title,lambda checked=False,v=value:self.change_appearance(v))
            action.setCheckable(True);action.setChecked(value==theme.preference());group.addAction(action)
            self.appearance_actions[value]=action

    def change_appearance(self,value):
        try:theme.save_preference(value)
        except OSError as exc:self.statusBar().showMessage(tr('无法保存外观设置：')+str(exc))
        theme.apply(QApplication.instance(),value)
        self.appearance_actions[value].setChecked(True)

    def build_language_menu(self,menu):
        """1.5.1: interface language; always also labelled in English so anyone can find it."""
        title=tr('语言')
        language=menu.addMenu(title if title=='Language' else f'{title} / Language')
        group=QActionGroup(self);group.setExclusive(True)
        for code,name in i18n.LANGUAGES:
            action=language.addAction(name,lambda checked=False,c=code:self.change_language(c))
            action.setCheckable(True);action.setChecked(code==i18n.language());group.addAction(action)
        self.language_menu=language

    def change_language(self,code):
        if code==i18n.language():return
        try:i18n.save_language(code)
        except OSError as exc:return self.error(tr('无法保存语言设置：')+str(exc))
        # Ask in the chosen language, and in the current one when the user may not read it.
        lines=[i18n.tr_in(code,'界面语言将在重新启动 LUMEN RAW 后切换为 {name}。现在重新启动吗？',name=i18n.language_name(code))]
        current=tr('界面语言将在重新启动 LUMEN RAW 后切换为 {name}。现在重新启动吗？',name=i18n.language_name(code))
        if current not in lines:lines.append(current)
        box=QMessageBox(self);box.setWindowTitle('LUMEN RAW');box.setIcon(QMessageBox.Icon.Question)
        box.setText('\n\n'.join(lines))
        restart=box.addButton(i18n.tr_in(code,'立即重新启动'),QMessageBox.ButtonRole.AcceptRole)
        box.addButton(i18n.tr_in(code,'稍后'),QMessageBox.ButtonRole.RejectRole)
        box.exec()
        if box.clickedButton() is restart:
            self.restart_requested=True
            self.close()
            if not self.closing and self.isVisible():
                self.restart_requested=False  # closing was cancelled (unsaved edits or work in progress)
        else:
            self.statusBar().showMessage(i18n.tr_in(code,'语言设置已保存，下次启动时生效。'))

    def configure_watermark(self):
        if self.work.busy(A.AI, A.EXPORTING, A.LOADING):return
        self.watermark_dialog=WatermarkDialog(self)
        if self.watermark_dialog.exec()==QDialog.DialogCode.Accepted:
            self.edits['watermark']=self.watermark_dialog.settings
            self.watermark_editor.set_settings(self.edits['watermark'])
            self.changed();self.commit()

    def open_ai(self,kind):
        if not self.work.can_start(A.AI):return
        self.ai_dialog=EnhancementDialog(self,kind)
        self.ai_dialog.exec()

    def open_merge(self,kind):
        if not self.work.can_start(A.AI):return
        from .merge_dialog import MergeDialog
        self.merge_dialog=MergeDialog(self,kind,self.selected_paths())
        self.merge_dialog.exec()

    def resume_after_ai(self):
        self.next_film_thumbnails()
        if self.source is not None:
            self.timer.start();self.detail_timer.start(220)
            self.update_thumbnails()

    def refresh_access(self):
        # The tab bar and scroll areas remain operable even without an image.
        active=self.source is not None and not self.work.busy(A.LOADING, A.AI)
        self.tabs.setEnabled(True)
        sandbox = self.source is None and not self.work.busy(A.LOADING, A.AI)
        for index, name in enumerate(self.tab_keys):
            trial = sandbox and name in ('basic', 'color', 'masks', 'effects', 'details', 'retouch')
            self.tabs.widget(index).widget().setEnabled(active or trial)
        for button in self.ai_mask_buttons:
            button.setEnabled(active and not self.work.active(A.SELECTION))
        self.lens_section.setEnabled(active)
        self.develop_combo.setEnabled(active)
        self.fine_mask_check.setEnabled(active)
        self.backend_combo.setEnabled(active)
        self.menu_save.setEnabled(active);self.menu_export.setEnabled(active and not self.work.busy(A.EXPORTING))
        self.menu_album.setEnabled((bool(self.documents) or self.library_structure_dirty) and not self.work.busy(A.AI))
