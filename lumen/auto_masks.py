"""Automatic masks integrated with the existing non-destructive mask stack.

1.7.0: an AI mask appears at once from the quick pass (network + guided filter on the
preview), then a fine pass refines its edges on the original photograph in the background
(``selection.fine``) and replaces it — one more undo step.  Masks of older projects can be
refined with 精细化所选蒙版.

2.1.0: landscape masks (water, vegetation, mountains, buildings, ground) and objects picked with
a click (Shift adds to the selected object, Alt takes away).
"""
import copy
import time
from PySide6.QtWidgets import QHBoxLayout, QPushButton, QLabel, QCheckBox, QComboBox
from .widgets import AdjustSlider
from .scheduler import Activity as A
from . import engine, model, selection, viewport, host
from .i18n import tr, setting, save_setting

#: settings.ini key of the fine-edge option (on by default).
FINE_SETTING = 'fine_masks'


class AutoMaskMixin:
    def build_auto_masks(self,layout):
        title=QLabel(tr('自动选择  /  AI MASKS'))
        title.setObjectName('section')
        layout.addWidget(title)
        row=QHBoxLayout()
        self.ai_mask_buttons=[]
        for text,kind in [(tr('天空'),'sky'),(tr('人物'),'person'),(tr('背景'),'background')]:
            b=self.button(text,lambda checked=False,k=kind:self.create_auto_mask(k))
            row.addWidget(b);self.ai_mask_buttons.append(b)
        layout.addLayout(row)
        second=QHBoxLayout()
        for text,kind in [(tr('主体'),'subject'),(tr('近景'),'foreground')]:
            b=self.button(text,lambda checked=False,k=kind:self.create_auto_mask(k))
            second.addWidget(b);self.ai_mask_buttons.append(b)
        layout.addLayout(second)
        # 2.1.0: landscape groups, one network for all five.
        for kinds in ((('水面','water'),('植被','vegetation'),('山体','mountain')),(('建筑','building'),('地面','ground'))):
            row=QHBoxLayout()
            for text,kind in kinds:
                b=self.button(tr(text),lambda checked=False,k=kind:self.create_auto_mask(k))
                row.addWidget(b);self.ai_mask_buttons.append(b)
            layout.addLayout(row)
        self.object_button=QPushButton(tr('点选物体'))
        self.object_button.setCheckable(True)
        self.object_button.setToolTip(tr('单击画面中的物体生成蒙版；Shift + 单击加选，{OPTION} + 单击减选所选物体蒙版。', OPTION=host.OPTION))
        self.object_button.toggled.connect(self.object_selection_mode)
        layout.addWidget(self.object_button)
        self.color_region_button=QPushButton(tr('点选相似颜色区域'))
        self.color_region_button.setCheckable(True)
        self.color_region_button.toggled.connect(self.color_selection_mode)
        layout.addWidget(self.color_region_button)
        self.color_tolerance=AdjustSlider(tr('相似颜色容差'),1,60)
        self.color_tolerance.default_value=18
        self.color_tolerance.setValue(18)
        layout.addWidget(self.color_tolerance)
        tip=QLabel(tr('主体识别显著对象；近景按相对深度估算较近区域。\n背景为主体的反选。自动蒙版可用画笔修整，结果随工程保存。')+
                   tr('\n水面、植被、山体、建筑、地面按风光语义识别；点选物体可识别任意单个物体。'))
        tip.setWordWrap(True);tip.setObjectName('subtle');layout.addWidget(tip)
        self.refine_mask_check=QCheckBox(tr('画笔修整自动蒙版'))
        self.refine_mask_check.toggled.connect(self.update_tool)
        layout.addWidget(self.refine_mask_check)
        # 1.7.0: fine edges on the original photograph.
        self.fine_mask_check=QCheckBox(tr('精细边缘（读取原图，较慢）'))
        self.fine_mask_check.setToolTip(tr('AI 蒙版先按预览快速生成，再读取原图，在最长 {edge} 像素上按颜色细化发丝、毛发、枝叶等边缘，完成后自动替换（约多 5–10 秒，可撤销）。', edge=selection.FINE_EDGE))
        self.fine_mask_check.setChecked(setting(FINE_SETTING,'1')!='0')
        self.fine_mask_check.toggled.connect(lambda on:save_setting(FINE_SETTING,'1' if on else '0'))
        layout.addWidget(self.fine_mask_check)
        self.fine_mask_button=self.button(tr('精细化所选蒙版'),self.refine_selected_mask)
        self.fine_mask_button.setToolTip(tr('在原图上细化所选 AI 蒙版的边缘，例如旧版本创建的蒙版'))
        self.fine_mask_button.setEnabled(False)
        layout.addWidget(self.fine_mask_button)
        self.canvas.color_sampled.connect(self.pick_color_region)

    def color_selection_mode(self,checked):
        if checked:
            self.wb_button.setChecked(False)
            self.object_button.setChecked(False)
            self.statusBar().showMessage(tr('点击画面中的颜色区域；容差越大，连通选区越宽。'))
        self.update_tool()

    def object_selection_mode(self,checked):
        if checked:
            self.wb_button.setChecked(False)
            self.color_region_button.setChecked(False)
            self.statusBar().showMessage(tr('单击要选择的物体；Shift + 单击加选，{OPTION} + 单击减选。', OPTION=host.OPTION))
        self.update_tool()

    def pick_object(self,point,mode):
        """2.1.0: a click with 点选物体: a new object mask, or one more click of the selected one."""
        if self.source is None or not self.work.can_start(A.SELECTION):return
        selected=self.selected_mask()
        if mode!='new' and (selected is None or selected['kind']!='object'):
            if mode=='subtract':
                return self.statusBar().showMessage(tr('先单击选择一个物体，再用 {OPTION} + 单击减选。', OPTION=host.OPTION))
            mode='new'
        if mode=='new':
            if len(self.edits['masks'])>=32:
                return self.error(tr('最多支持 32 个蒙版。'))
            points=[list(point)+[1]]
        else:
            points=copy.deepcopy(selected['points'])+[list(point)+[0 if mode=='subtract' else 1]]
            if len(points)>model.OBJECT_POINTS:
                return self.statusBar().showMessage(tr('一个物体蒙版最多 {count} 次点选。', count=model.OBJECT_POINTS))
        self.work.begin(A.SELECTION)
        token,source,corrections=self.document_token,self.source,copy.deepcopy(self.edits)
        index=self.current_mask if mode!='new' else None
        previous=copy.deepcopy(selected['points']) if mode!='new' else None
        key=(token,engine._key(corrections.get('develop',{}),corrections.get('lens'),corrections.get('retouch'),engine.process_version(corrections)))
        self.statusBar().showMessage(tr('正在识别物体…'))
        def work():
            rgb=engine.selection_view(source,corrections)
            return selection.object_mask(rgb,points,key)
        def ready(alpha):
            self.work.end(A.SELECTION)
            if token!=self.document_token:return
            if float((alpha>.5).mean())<.00005:
                return self.statusBar().showMessage(tr('没有识别到物体；可换个位置点击，或用画笔蒙版。'))
            if index is not None:
                masks=self.edits['masks']
                if not (0<=index<len(masks) and masks[index]['kind']=='object' and masks[index].get('points')==previous):
                    return
            self.commit()
            raster=selection.encode(alpha)
            if index is None:
                mask=model.new_mask('object',len(self.edits['masks'])+1)
                mask.update(raster=raster,feather=3.,points=points)
                self.edits['masks'].append(mask)
                self.current_mask=len(self.edits['masks'])-1
            else:
                mask=self.edits['masks'][index]
                mask.update(raster=raster,points=points)
            self.refresh()
            self.changed();self.commit()
            self.statusBar().showMessage(tr('已选择{name} · Shift + 单击加选，{OPTION} + 单击减选', name=mask['name'], OPTION=host.OPTION))
            if self.fine_mask_check.isChecked():
                self.refine_masks_later([('object',raster)])
        def fail(text):
            self.work.end(A.SELECTION)
            if token==self.document_token:self.error(tr('物体识别失败：')+text)
        self.job(work,ready,fail)

    def pick_color_region(self,point):
        self.create_auto_mask('color',point)
        self.color_region_button.setChecked(False)

    def create_auto_mask(self,kind,point=None):
        if self.source is None or not self.work.can_start(A.SELECTION):return
        if len(self.edits['masks'])>=32:
            return self.error(tr('最多支持 32 个蒙版。'))
        self.work.begin(A.SELECTION)
        for b in self.ai_mask_buttons:b.setEnabled(False)
        self.color_region_button.setEnabled(False)
        token=self.document_token
        source=self.source
        corrections=copy.deepcopy(self.edits)
        cuda=self.backend_combo.currentIndex()==0
        tolerance=self.color_tolerance.spin.value()
        self.statusBar().showMessage(tr('正在本地识别选区…'))
        def work():
            # Masks are drawn on the lens-corrected frame (1.5.1), retouched (2.1.0).
            rgb=engine.selection_view(source,corrections)
            if kind=='color':
                alpha=selection.color_region(rgb,point,tolerance)
                provider=tr('连通颜色选择')
            else:alpha,provider=selection.automatic(rgb,kind,cuda)
            return alpha,provider
        def release():
            self.work.end(A.SELECTION)
            for b in self.ai_mask_buttons:b.setEnabled(True)
            self.color_region_button.setEnabled(True)
        def ready(result):
            release()
            if token!=self.document_token:return
            alpha,provider=result
            if float((alpha>.5).mean())<.0003:
                self.statusBar().showMessage(tr('没有识别到明确区域；可改用颜色点选或画笔蒙版。'))
                return
            self.commit()
            mask=model.new_mask(kind,len(self.edits['masks'])+1)
            # 1.6.1: network masks now follow the photo's edges; colour picks stay a hard flood fill.
            mask.update(raster=selection.encode(alpha),feather=10. if kind=='color' else 3.)
            self.edits['masks'].append(mask)
            self.current_mask=len(self.edits['masks'])-1
            self.refresh()
            self.changed();self.commit()
            self.statusBar().showMessage(tr('已创建{name} · {provider} · 可继续调整局部参数', name=mask["name"], provider=provider))
            if self.fine_mask_check.isChecked():
                self.refine_masks_later([(kind,mask['raster'])])
        def fail(text):
            release()
            if token==self.document_token:self.error(tr('自动选择失败：')+text)
        self.job(work,ready,fail)

    # 1.7.0: fine edges.

    def fine_wanted(self,mask):
        """An AI mask whose stored raster is coarser than its fine version would be."""
        if not mask or mask.get('kind') not in selection.FINE_KINDS or not mask.get('raster') or not self.info:
            return False
        size=selection.fine_size(self.info.get('width') or 1,self.info.get('height') or 1)
        return max(selection.decode(mask['raster']).shape[:2])<max(size)

    def refresh_fine_button(self):
        if hasattr(self,'fine_mask_button'):
            mask=self.selected_mask()
            pending=mask is not None and mask.get('raster') in getattr(self,'fine_pending',set())
            self.fine_mask_button.setEnabled(self.source is not None and self.fine_wanted(mask) and not pending)

    @property
    def fine_busy(self):
        return bool(getattr(self,'fine_pending',None))

    def refine_selected_mask(self):
        mask=self.selected_mask()
        if self.fine_wanted(mask):
            self.refine_masks_later([(mask['kind'],mask['raster'])])

    def refine_masks_later(self,items):
        """Refine AI masks (``(kind, raster)`` of the quick pass) on the original photograph.

        The work runs on its own thread, not the image job queue, so the preview keeps updating
        while the masks are refined; one pass at a time, later requests wait for it.  Each
        finished raster replaces the quick one wherever it still is."""
        items=[(k,r) for k,r in items if k in selection.FINE_KINDS and r]
        if not items or self.source is None or not self.info:
            return
        if not hasattr(self,'fine_relay'):
            from .nl_panel import _Relay
            self.fine_relay,self.fine_pending,self.fine_waiting=_Relay(self),set(),[]
        if self.fine_pending:
            self.fine_waiting+=[(self.document_token,item) for item in items]
            self.fine_pending.update(r for _,r in items)
            self.refresh_fine_button()
            return
        self.fine_pending.update(r for _,r in items)
        self.refresh_fine_button()
        if self.detail_source is None:
            self.detail_source=viewport.DetailSource(self.source_path, self.edits)
        holder,token,corrections=self.detail_source,self.document_token,copy.deepcopy(self.edits)
        width=self.info.get('width') or self.source.shape[1]
        height=self.info.get('height') or self.source.shape[0]
        started=time.perf_counter()
        self.statusBar().showMessage(tr('正在读取原图并精细化蒙版边缘…'))
        def work():
            target=max(selection.fine_size(width,height))
            level=0
            while max(viewport.level_size(width,height,level+1))>=target:
                level+=1
            guide=selection.fine_guide(holder.level(level),corrections)
            done={}
            for kind,raster in items:
                alpha=selection.refine_fine(kind,selection.decode(raster),guide)
                if alpha is not None:
                    done[raster]=selection.encode(alpha)
            return done
        def finish():
            self.fine_pending.clear()
            waiting=[item for t,item in self.fine_waiting if t==self.document_token]
            self.fine_waiting=[]
            self.refresh_fine_button()
            if waiting:
                self.refine_masks_later(waiting)
        def ready(done):
            if token==self.document_token and not self.closing:
                count=self.replace_rasters(done)
                if count:
                    self.statusBar().showMessage(tr('已精细化 {count} 个蒙版的边缘 · {seconds} 秒 · 可撤销', count=count,
                                                    seconds=f'{time.perf_counter()-started:.1f}'))
            finish()
        def fail(error):
            if token==self.document_token and not self.closing:
                text=str(error).strip().splitlines()[-1][:120] if str(error).strip() else type(error).__name__
                self.statusBar().showMessage(tr('精细化蒙版失败，保留快速蒙版：')+text)
            finish()
        from .nl_panel import run_async
        run_async(self.fine_relay,work,ready,fail)

    def replace_rasters(self,done):
        """Swap quick mask rasters for their fine versions in the current edits (and in the last
        natural-language result, so its strength slider still applies).  Returns how many."""
        def swap(edits):
            count=0
            for mask in (edits or {}).get('masks',[]):
                if mask.get('raster') in done:
                    mask['raster']=done[mask['raster']];count+=1
            return count
        if not done:return 0
        self.commit()
        count=swap(self.edits)
        if getattr(self,'nl_plan',None) is not None and getattr(self,'nl_applied',None) is not None:
            swap(self.nl_plan.target);swap(self.nl_applied)
        if count:
            self.refresh();self.changed();self.commit()
        return count

    def build_develop_profile(self,layout):
        self.develop_combo=QComboBox()
        self.develop_combo.addItems([tr('相机参考显影'),tr('线性显影（旧版）')])
        self.develop_combo.currentIndexChanged.connect(self.change_develop_profile)
        layout.addWidget(self.develop_combo)
        self.develop_hint=QLabel(tr('RAW 默认以相机预览为亮度与色彩参考，曝光与饱和度滑块仍从 0 开始。'))
        self.develop_hint.setObjectName('subtle');self.develop_hint.setWordWrap(True)
        layout.addWidget(self.develop_hint)
        self.raw_copy_button = self.button(tr('对比并另存 RAW 工程…'), self.save_raw_copy)
        self.raw_copy_button.hide()
        layout.addWidget(self.raw_copy_button)
        # 1.6.0: process version of the recipe; projects from 1.x keep version 1 until upgraded.
        row=QHBoxLayout()
        self.process_label=QLabel();self.process_label.setObjectName('subtle');self.process_label.setWordWrap(True)
        row.addWidget(self.process_label,1)
        self.process_button=self.button(tr('升级'),self.upgrade_process)
        self.process_button.setToolTip(tr('改用处理版本 2：曝光、白平衡与亮部／暗部在线性光下计算，高光和饱和色彩保留更多层次；数值不变，画面会有变化，可撤销。'))
        row.addWidget(self.process_button)
        layout.addLayout(row)

    def refresh_process(self):
        version=self.edits.get('process',1)
        self.process_label.setText(tr('处理版本 2 · 场景参考') if version==2 else tr('处理版本 1 · 1.x 旧版渲染'))
        self.process_label.setToolTip(tr('处理版本 2（1.6.0）：RAW 解码不截断色域外颜色；曝光、白平衡与亮部／暗部在线性光下计算（亮部／暗部为边缘感知的局部色调映射），显影曲线作为色调映射，超出 sRGB 的颜色按 OkLCh 保持色相与明度压缩；饱和度、色彩混合器与色彩分级在 OkLCh 中计算。') if version==2
                                      else tr('1.6.0 之前保存的工程使用处理版本 1，画面与旧版完全一致。'))
        self.process_button.setVisible(version==1)
        self.process_button.setEnabled(self.source is not None)

    def upgrade_process(self):
        if self.source is None or self.edits.get('process',1)==2:return
        self.commit()
        self.edits['process']=2
        self.refresh();self.changed();self.commit()
        from . import host
        self.statusBar().showMessage(tr('已改用处理版本 2 · {v} 可撤销', v=host.keys('Ctrl+Z')))

    def change_develop_profile(self,index):
        if self.refreshing or self.source is None:return
        self.edits['develop']['mode']='camera' if index==0 else 'linear'
        # 2.3.1: back to the camera reference takes the photo's current one (brightness and colour),
        # so a project made before the colour reference can adopt it.
        if index==0 and (self.info.get('develop') or {}).get('mode')=='camera':
            self.edits['develop']=copy.deepcopy(self.info['develop'])
        self.changed();self.commit()
