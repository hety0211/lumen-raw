"""Exclusive AI enhancement workspace; completed DNG copies join the filmstrip."""
import copy
import os
import threading
import time
from pathlib import Path
from PySide6.QtCore import Qt,QTimer,Signal,QRectF
from PySide6.QtGui import QPixmap,QPainter,QPen,QColor
from PySide6.QtWidgets import (QDialog,QVBoxLayout,QHBoxLayout,QFormLayout,QLabel,QWidget,
    QComboBox,QSpinBox,QPushButton,QLineEdit,QFileDialog,QProgressBar,QSizePolicy)
from . import engine,denoise,restoration,large_image
from .scheduler import Activity as A
from . import ai_worker, compute
from .widgets import qimage
from .i18n import tr, setting, save_setting


def preview_rect(width, height, point):
    """Fixed-size detail window in the cropped, rotated output, including corners."""
    def span(length, value):
        left = max(0, min(length - 192, round(value * length) - 96))
        return left, min(length, left + 192)
    x0, x1 = span(width, point[0])
    y0, y1 = span(height, point[1])
    return x0, y0, x1, y1


class DetailPicker(QWidget):
    changed = Signal()

    def __init__(self, owner):
        super().__init__()
        self.setMinimumSize(175, 145)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setCursor(Qt.CursorShape.CrossCursor)
        self.point = (.5, .5)
        self.photo = None
        if owner.source is not None:
            view = owner.rendered if owner.rendered is not None else engine.develop_view(owner.source, owner.edits)
            self.photo = qimage(engine.resize_limit(engine.crop_rotate(view, owner.edits), 512))
            self.size_px = engine.display_size(owner.edits, (owner.info['width'], owner.info['height']))

    def bounds(self):
        w, h = self.size_px
        scale = min((self.width()-8)/w, (self.height()-8)/h)
        return QRectF((self.width()-w*scale)/2, (self.height()-h*scale)/2, w*scale, h*scale)

    def paintEvent(self, event):
        if self.photo is None:
            return
        painter = QPainter(self)
        box = self.bounds()
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        painter.drawImage(box, self.photo)
        w, h = self.size_px
        x, y, right, bottom = preview_rect(w, h, self.point)
        rect = QRectF(box.x()+box.width()*x/w, box.y()+box.height()*y/h,
                      box.width()*(right-x)/w, box.height()*(bottom-y)/h)
        for shade, width in (('#16181a', 4), ('#ffcb72', 2)):
            painter.setPen(QPen(QColor(shade), width))
            painter.drawRect(rect)

    def select(self, x, y):
        self.point = (min(1., max(0., x)), min(1., max(0., y)))
        self.update()
        self.changed.emit()

    def mousePressEvent(self, event):
        if self.photo is not None and event.button() == Qt.MouseButton.LeftButton:
            r, p = self.bounds(), event.position()
            if r.contains(p):
                self.select((p.x()-r.x())/r.width(), (p.y()-r.y())/r.height())

    def keyPressEvent(self, event):
        steps = {Qt.Key.Key_Left: (-1,0), Qt.Key.Key_Right: (1,0),
                 Qt.Key.Key_Up: (0,-1), Qt.Key.Key_Down: (0,1)}
        if self.photo is not None and event.key() in steps:
            dx, dy = steps[event.key()]
            self.select(self.point[0]+dx*96/self.size_px[0], self.point[1]+dy*96/self.size_px[1])
        else:
            super().keyPressEvent(event)


def strength_for(method):
    default = 70 if method == 'nafnet' else 35
    try:
        return max(0, min(100, int(setting('denoise_' + method, default))))
    except (TypeError, ValueError):
        return default


def reserve_copy(folder,stem,kind):
    folder=Path(folder).expanduser().resolve()
    if not folder.is_dir():raise ValueError(tr('副本目录不存在，请选择有效文件夹。'))
    suffix=tr('增强') if kind=='super' else tr('去杂色')
    for index in range(1,10000):
        target=folder/f'{stem}-{suffix}{"" if index==1 else "-"+str(index)}.dng'
        try:
            fd=os.open(target,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
            os.close(fd)
            return target
        except FileExistsError:continue
    raise ValueError(tr('同名副本过多，请更换目录。'))


class EnhancementDialog(QDialog):
    progressed=Signal(int,str)

    def __init__(self,owner,kind='super'):
        super().__init__(owner)
        if kind not in ('super','denoise'):raise ValueError(tr('未知增强类型'))
        self.owner=owner;self.kind=kind;self.busy=False;self.close_after=False
        self.cancel_event=threading.Event();self.output_path=None
        self.setWindowTitle(tr('AI 超分辨率') if kind=='super' else tr('AI 去杂色'))
        self.resize(850,720)
        root=QVBoxLayout(self)
        title=QLabel(tr('AI 超分辨率  /  SUPER RESOLUTION') if kind=='super' else tr('AI 去杂色  /  DENOISE'))
        title.setObjectName('section');root.addWidget(title)
        self._prepared = None
        self.picker = DetailPicker(owner)
        self.before, self.after = QLabel(), QLabel()
        previews = QHBoxLayout()
        for label, text, stretch in ((self.picker, tr('点击照片选择预览位置'), 4),
                                     (self.before, tr('原始细节'), 5), (self.after, tr('处理后细节'), 5)):
            column = QVBoxLayout()
            caption = QLabel(text)
            caption.setAlignment(Qt.AlignmentFlag.AlignCenter)
            column.addWidget(caption)
            if label is not self.picker:
                label.setAlignment(Qt.AlignmentFlag.AlignCenter)
                label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
                label.setMinimumSize(200, 180)
                label.setObjectName('preview')
            column.addWidget(label, 1)
            previews.addLayout(column, stretch)
        root.addLayout(previews, 1)
        self.options=QWidget();form=QFormLayout(self.options);root.addWidget(self.options)
        self.method=QComboBox()
        if kind=='super':
            self.method.addItems([tr('高画质 · Real-ESRGAN 2× / 4×'),tr('快速 · Real-ESRGAN compact')])
        else:
            self.method.addItem(tr('真实噪声 · NAFNet SIDD'), 'nafnet')
            self.method.addItem(tr('高画质 · DRUNet 细节保留'), 'drunet')
            self.method.addItem(tr('快速 · FFDNet 自适应降噪'), 'ffdnet')
        form.addRow(tr('算法'),self.method)
        self.scale=QComboBox();self.scale.addItems([tr('2× · 像素数量 4 倍'),tr('4× · 像素数量 16 倍')])
        self.amount=QSpinBox();self.amount.setRange(0,100)
        if kind=='denoise':
            self.amount.setValue(strength_for('nafnet'))
            self.amount.valueChanged.connect(self.remember_strength)
            self.method.currentIndexChanged.connect(self.restore_strength)
        form.addRow(tr('增强倍率') if kind=='super' else tr('去杂色强度'),self.scale if kind=='super' else self.amount)
        if kind=='denoise':form.addRow(QLabel(tr('DRUNet / FFDNet：35 为噪声基准；NAFNet：70 为混合强度。')))
        self.plan = QLabel()
        self.plan.setWordWrap(True)
        self.plan.setObjectName('subtle')
        form.addRow(self.plan)
        self.folder=QLineEdit(str(Path(owner.source_path).parent) if owner.source_path else '')
        browse=QPushButton(tr('选择目录'));browse.clicked.connect(self.choose_folder)
        row=QHBoxLayout();row.addWidget(self.folder);row.addWidget(browse);form.addRow(tr('副本保存目录'),row)
        info=QLabel(tr('处理当前成片并生成 16 位线性 DNG 副本，自动加入下方选片栏。\n当前调色与裁切会写入副本；原片保留。水印在最终导出时添加。\n运算期间优先执行此任务，暂停新的预览和缩略图计算，可取消。'))
        info.setWordWrap(True);root.addWidget(info)
        self.progress=QProgressBar();self.progress.setRange(0,100);root.addWidget(self.progress)
        self.status=QLabel();self.status.setWordWrap(True);root.addWidget(self.status)
        buttons=QHBoxLayout();self.preview_button=QPushButton(tr('预览所选细节'));self.run_button=QPushButton(tr('生成增强副本') if kind=='super' else tr('生成去杂色副本'))
        self.run_button.setObjectName('primary');self.cancel_button=QPushButton(tr('关闭'))
        self.preview_button.clicked.connect(lambda:self.start(True));self.run_button.clicked.connect(lambda:self.start(False));self.cancel_button.clicked.connect(self.reject)
        buttons.addWidget(self.preview_button);buttons.addStretch();buttons.addWidget(self.cancel_button);buttons.addWidget(self.run_button);root.addLayout(buttons)
        self.progressed.connect(self.on_progress)
        active=owner.source is not None
        self.picker.setEnabled(active)
        self.options.setEnabled(active);self.preview_button.setEnabled(active);self.run_button.setEnabled(active)
        self.picker.changed.connect(self.invalidate)
        self.method.currentIndexChanged.connect(self.invalidate)
        self.scale.currentIndexChanged.connect(self.invalidate)
        self.amount.valueChanged.connect(self.invalidate)
        self.invalidate()

    def restore_strength(self):
        self.amount.blockSignals(True)
        self.amount.setValue(strength_for(self.method.currentData()))
        self.amount.blockSignals(False)

    def remember_strength(self, value):
        try:
            save_setting('denoise_' + self.method.currentData(), value)
        except OSError:
            pass

    def invalidate(self):
        self.before.clear()
        self.after.clear()
        self.progress.setValue(0)
        self.too_large = False
        if self.picker.photo is None:
            return
        w, h = self.picker.size_px
        self.status.setText(tr('预览所选细节') + f' · {min(w,192)} × {min(h,192)} px')
        scale = (2, 4)[self.scale.currentIndex()] if self.kind == 'super' else 1
        gpu = self.owner.backend_combo.currentIndex() == 0 and compute.requested_mode() != 'cpu'
        name = 'GPU' if gpu and compute.preferred_adapter() else 'CPU'
        if self.kind == 'super' and self.method.currentIndex() == 0:
            name += ' · ' + (f'×{scale} FP16 + FP32' if restoration._mixed_model(scale,gpu)
                             else 'x4plus · ' + tr('标准精度'))
        elif self.method.currentData() == 'nafnet':
            name += ' · ' + (tr('混合 BF16（FP32 运算）') if restoration._nafnet_model(gpu)
                            else tr('标准精度'))
        self.plan.setText(tr('预计使用 {device}', device=name) + f'   ·   {w*scale} × {h*scale} px')
        self.too_large = w*h*scale**2 > engine.MAX_EXPORT_PIXELS
        self.run_button.setEnabled(not self.too_large)
        if self.too_large:
            self.status.setText(tr('放大后超过 4 亿像素，请先裁切或降低倍数。'))

    def choose_folder(self):
        path=QFileDialog.getExistingDirectory(self,tr('选择副本保存目录'),self.folder.text())
        if path:self.folder.setText(path)

    def on_progress(self,value,text):
        self.progress.setValue(value);self.status.setText(text)

    def start(self,preview=False):
        w=self.owner
        if self.busy or w.source is None or not w.work.can_start(A.AI):return
        if not preview and self.too_large:
            return
        if not preview and not Path(self.folder.text()).is_dir():
            self.status.setText(tr('请选择有效的副本保存目录。'));return
        self.busy=True;w.work.begin(A.AI);self.cancel_event.clear()
        self.picker.setEnabled(False)
        self.options.setEnabled(False);self.preview_button.setEnabled(False);self.run_button.setEnabled(False)
        self.cancel_button.setText(tr('取消运算'));self.progress.setValue(0)
        w.timer.stop();w.detail_timer.stop();w.cancel_detail()
        self.status.setText(tr('等待已开始的任务结束，然后优先进行 AI 运算…'))
        # 2.3.1: the copy keeps its lens facts and whether it is already corrected or cropped.
        from . import lens
        self._request=dict(preview=preview,path=w.source_path,edits=copy.deepcopy(w.edits),
                           lens=lens.copy_record(w.info.get('lens_exif'),w.edits,w.info.get('lens_match')),
                           photo=copy.deepcopy(w.info.get('photo',{})),scale=[2,4][self.scale.currentIndex()],
                           amount=self.amount.value(),point=self.picker.point,
                           method=self.method.currentData() if self.kind=='denoise' else self.method.currentIndex(),
                           cuda=w.backend_combo.currentIndex()==0,folder=self.folder.text())
        self.wait_for_idle()

    def wait_for_idle(self):
        if self.cancel_event.is_set():self.finished_work();return
        if self.owner.jobs:
            QTimer.singleShot(30,self,self.wait_for_idle);return
        w=self.owner;request=self._request
        # Free full-frame caches before allocating the potentially 4x larger copy.
        w.reset_resolution();w.update_display()
        def work():
            r=request;target=None
            try:
                stat = Path(r['path']).stat()
                key = (r['path'], stat.st_ino, stat.st_size, stat.st_mtime_ns, r['edits'], r['cuda'])
                if self._prepared is not None and self._prepared[0] == key:
                    rgb = self._prepared[1]
                else:
                    self._prepared = None
                    self.progressed.emit(2,tr('正在读取全尺寸原片…'))
                    source,_=engine.load_image(r['path'],None,edits=r['edits'])
                    if self.cancel_event.is_set():raise InterruptedError(tr('已取消'))
                    self.progressed.emit(8,tr('正在应用当前编辑…'))
                    rgb=engine.process(source,r['edits'],engine.Backend('auto' if r['cuda'] else 'cpu'));del source
                self._prepared = None
                available = large_image.available_memory()
                if r['preview'] and rgb.nbytes <= 512*1024**2 and available and available > 4*rgb.nbytes:
                    self._prepared = key, rgb
                if not r['preview']:large_image.validate_size((rgb.shape[0]*(r['scale'] if self.kind=='super' else 1),rgb.shape[1]*(r['scale'] if self.kind=='super' else 1)))
                noise_reference=denoise.noise_level(rgb) if self.kind=='denoise' else None
                region=None
                if r['preview']:
                    h,w=rgb.shape[:2];region=preview_rect(w,h,r['point'])
                    before=rgb[region[1]:region[3],region[0]:region[2]].copy()
                self.progressed.emit(15,tr('正在执行 AI 运算…'))
                ai_worker.set_status_listener(lambda text:self.progressed.emit(15,text))
                started = time.monotonic()
                previous = 0
                def progress(done, total):
                    nonlocal started, previous
                    if done <= previous:
                        started = time.monotonic()
                    previous = done
                    text = tr('正在计算 · 分块 {done} / {total}', done=done, total=total)
                    if 2 <= done < total:
                        seconds = (time.monotonic()-started)*(total-done)/done
                        text += ' · ' + tr('预计剩余 {seconds} 秒', seconds=max(1,round(seconds)))
                    self.progressed.emit(15+round(78*done/total),text)
                if self.kind=='super':
                    if r['method']==0:output,backend=restoration.super_resolution(rgb,r['scale'],r['cuda'],progress,self.cancel_event,region=region)
                    else:
                        output,backend=engine.super_resolve(rgb,r['scale'],':builtin:',r['cuda'],progress,self.cancel_event,region=region)
                else:
                    algorithm={'nafnet':restoration.denoise, 'drunet':restoration.drunet_denoise,
                               'ffdnet':denoise.process}[r['method']]
                    output,backend=algorithm(rgb,r['amount'],r['cuda'],progress,self.cancel_event,
                                             noise_reference=noise_reference,region=region)
                if self.cancel_event.is_set():raise InterruptedError(tr('已取消'))
                ai_worker.set_status_listener(None)
                notice=compute.state.snapshot()[3]
                if notice in ai_worker.CRASH_NOTICES:backend+='\n'+notice
                elif 'CPUExecutionProvider' in backend and r['cuda'] and compute.requested_mode() != 'cpu':
                    backend += ' · ' + tr('GPU 不可用，已使用 CPU。')
                if r['preview']:return dict(before=before,after=output,backend=backend)
                del rgb
                self.progressed.emit(96,tr('正在保存 DNG 副本…'))
                target=reserve_copy(r['folder'],Path(r['path']).stem,self.kind)
                engine.export_image(target,output,photo=r['photo'],provenance=dict(operation=self.kind,source=Path(r['path']).name,backend=backend,scale=r['scale'] if self.kind=='super' else 1,amount=r['amount'] if self.kind=='denoise' else 0,lens=r['lens']))
                if self.cancel_event.is_set():raise InterruptedError(tr('已取消'))
                return dict(path=str(target),backend=backend,shape=output.shape)
            except BaseException:
                ai_worker.set_status_listener(None)
                if target is not None and target.exists():target.unlink()
                raise
        def ready(result):
            if self.cancel_event.is_set():
                if 'path' in result:Path(result['path']).unlink(missing_ok=True)
                self.finished_work()
                return
            self.finished_work()
            if request['preview']:
                for label,rgb in ((self.before,result['before']),(self.after,result['after'])):
                    pixmap = QPixmap.fromImage(qimage(rgb))
                    label.setPixmap(pixmap.scaled(label.width()-8, label.height()-8,
                                    Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation))
                self.progress.setValue(100);self.status.setText(result['backend'])
            else:
                self.output_path=result['path'];w.add_documents([self.output_path])
                document=w.documents[self.output_path]
                document['edits']['watermark']=copy.deepcopy(request['edits']['watermark'])
                document['initialized']=True
                w.open_path(self.output_path)
                self.status.setText(tr('已生成副本 · ')+result['backend'])
                w.statusBar().showMessage(self.status.text(), 8000)
                super(EnhancementDialog,self).accept()
        def fail(text):
            cancelled=self.cancel_event.is_set();self.finished_work()
            if not self.close_after:self.status.setText(tr('已取消，未生成副本。') if cancelled else tr('处理失败：')+text)
        w.job(work,ready,fail,priority=10)

    def finished_work(self):
        self.busy=False;self.owner.work.end(A.AI)
        self.picker.setEnabled(True)
        self.options.setEnabled(True);self.preview_button.setEnabled(True);self.run_button.setEnabled(not self.too_large);self.cancel_button.setText(tr('关闭'))
        self.owner.resume_after_ai()
        if self.close_after:super().reject()

    def done(self, result):
        self._prepared = None
        super().done(result)

    def reject(self):
        if self.busy:
            self.close_after=True;self.cancel_event.set();self.cancel_button.setEnabled(False)
            self.status.setText(tr('正在取消… 当前解码或保存阶段结束后关闭。'))
        else:super().reject()

    def closeEvent(self,event):
        if self.busy:self.reject();event.ignore()
        else:event.accept()
