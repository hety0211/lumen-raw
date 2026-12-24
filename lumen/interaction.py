"""Responsive, disposable slider previews. Only full renders may update editor state."""
from __future__ import annotations

import copy
import logging
import math
import time

import cv2
from PySide6.QtCore import QObject, QTimer
from PySide6.QtGui import QActionGroup

from . import engine, large_image, i18n, performance
from .i18n import tr
from .widgets import AdjustSlider, qimage, clipping_image

log = logging.getLogger(__name__)
MIB = 2**20
SIZES = (224, 256, 320, 384, 448, 512, 640, 800, 1024)


def constrained():
    remaining = large_image.available_memory()
    status = large_image.memory_status()
    return bool((remaining is not None and remaining < 2400 * MIB) or
                (status and status['physical_total'] <= 9 * 1024 * MIB))


class Draft:
    """Each active drag owns its cache. No mutable stage is shared with final processing."""

    def __init__(self, source, edits, mode, low, threads):
        self.source = source
        self.cache = engine.RenderCache((16 if low else 40) * MIB, (6 if low else 12) * MIB)
        self.proxy = None
        self.running = False
        self.frames = 0
        self.elapsed = 0.
        self.failed = False
        heavy = bool(edits['masks'] or engine.has_spatial(edits['adjustments']) or edits.get('lut'))
        self.target = {'fast': .026, 'auto': .037, 'quality': .060}[mode]
        # On two CPU threads a masked, high-DPI frame can miss several input events even at
        # 320 px. Keep ordinary adjustments sharper and respect the chosen quality floor.
        self.floor = SIZES.index({'fast': 224, 'auto': 256 if heavy else 320, 'quality': 384}[mode])
        ceiling = {'fast': 512, 'auto': 800, 'quality': 1024}[mode]
        self.ceiling = SIZES.index(min(640, ceiling) if low else ceiling)
        start = 320 if threads <= 2 else (512 if threads <= 6 or low else 640)
        index = SIZES.index(start) - (2 if heavy else 0) + {'fast': -1, 'auto': 0, 'quality': 1}[mode]
        self.index = min(self.ceiling, max(self.floor, index))

    def feedback(self, elapsed):
        # Hysteresis keeps levels stable without forcing a new cache on each update.
        self.elapsed = .65 * self.elapsed + .35 * elapsed if self.frames else elapsed
        self.frames += 1
        if self.frames >= 5 and self.elapsed > self.target * 1.35 and self.index > self.floor:
            self.index -= 1
            self.frames = 0
        elif self.frames >= 10 and self.elapsed < self.target * .55 and self.index < self.ceiling:
            self.index += 1
            self.frames = 0

    def draw(self, edits, backend, full_width, final, warnings, view=None):
        started = time.perf_counter()
        h, w = self.source.shape[:2]
        edge = max(w, h)
        if view:
            # Size the proxy for the visible region. In a 100% view a 320-pixel thumbnail
            # stretched across the full photo would leave very few pixels on screen.
            dw, dh = engine.display_size(edits, (w, h), final)
            edge = max(1., (view[2] - view[0]) * dw, (view[3] - view[1]) * dh)
        ratio = min(1., SIZES[self.index] / edge)
        shape = max(1, round(w * ratio)), max(1, round(h * ratio))
        if self.proxy is None or self.proxy.shape[1::-1] != shape:
            self.proxy = self.source if ratio == 1 else cv2.resize(self.source, shape, interpolation=cv2.INTER_AREA)
        region = None
        scale = max(.1, shape[0] / full_width)
        with engine.interactive_strips():
            if view:
                dw, dh = engine.display_size(edits, shape, final)
                x0, y0 = int(view[0] * dw), int(view[1] * dh)
                x1, y1 = math.ceil(view[2] * dw), math.ceil(view[3] * dh)
                pixels = engine.render_display(self.proxy, edits, backend, (x0, y0, x1, y1), final, scale)
                region = x0 / dw, y0 / dh, (x1 - x0) / dw, (y1 - y0) / dh
            else:
                pixels = engine.process(self.proxy, edits, backend, apply_crop=final,
                                        detail_scale=scale, cache=self.cache)
        return qimage(pixels), clipping_image(pixels, *warnings), region, time.perf_counter() - started


class Interaction(QObject):
    """Latest-value scheduler on the existing single image queue. Never backlog gestures."""

    def __init__(self, window):
        super().__init__(window)
        self.window = window
        self.active = None
        self.slider = None
        self.busy = False
        self.low = False
        self.mode = i18n.setting('preview_mode', 'auto')
        if self.mode not in ('fast', 'auto', 'quality'):
            self.mode = 'auto'
        self.idle = QTimer(self)
        self.idle.setSingleShot(True)
        self.idle.setInterval(400)
        self.idle.timeout.connect(self.resume)

    def install(self):
        w = self.window
        for control in w.findChildren(AdjustSlider):
            control.slider.sliderPressed.connect(self.pressed)
            control.slider.sliderReleased.connect(self.released)
        for widget in (w.histogram, w.curve, w.exposure_curve, *w.wheels.values()):
            widget.committed.connect(self.released)

    def menu(self, view):
        menu = view.addMenu(tr('交互预览'))
        group = QActionGroup(menu)
        for key, text in (('auto', tr('自动')), ('fast', tr('优先流畅')), ('quality', tr('优先画质'))):
            action = menu.addAction(text)
            action.setCheckable(True)
            group.addAction(action)
            action.setChecked(key == self.mode)
            action.triggered.connect(lambda checked=False, value=key: self.preference(value))

    def preference(self, value):
        self.mode = value
        try:
            i18n.save_setting('preview_mode', value)
        except OSError as error:
            self.window.error(str(error))

    def pressed(self):
        self.slider = self.sender()

    def dragging(self):
        w = self.window
        return ((self.slider is not None and self.slider.isSliderDown()) or w.histogram.drag is not None or
                w.curve.drag is not None or w.exposure_curve.drag_state is not None or
                any(wheel.dragging for wheel in w.wheels.values()))

    def pause(self):
        self.busy = True
        self.idle.start()

    def resume(self):
        w = self.window
        if w.closing:
            return
        if self.active is not None or w.canvas.pan is not None:
            self.idle.start()
            return
        self.busy = False
        w.library_worker.kick()
        w.next_film_thumbnails()
        if w.source is not None and not w.loading:
            w.prefetch_neighbours()

    def cancel(self):
        self.active = None
        self.slider = None
        self.window.canvas.clear_draft()

    def start(self):
        w = self.window
        if not self.dragging() or w.loading or w.crop_active or w.split_check.isChecked() or w.comparing:
            return False
        self.pause()
        w.timer.stop()
        w.detail_timer.stop()
        w.history_timer.stop()
        if self.active is None:
            self.active = Draft(w.source, w.edits, self.mode, self.low, performance.THREADS)
        if not self.active.running and not self.active.failed:
            self.submit(self.active)
        return True

    def submit(self, draft):
        w = self.window
        generation, edits = w.generation, copy.deepcopy(w.edits)
        final = w.final_view.isChecked()
        flags = w.shadow_warning.isChecked(), w.highlight_warning.isChecked()
        backend, width = w.backend, w.info.get('width', w.source.shape[1])
        draft.running = True
        view = None
        rect = w.canvas.image_rect()
        # Global statistics are cheaper to compute on the complete small proxy.
        a = edits['adjustments']
        if (w.canvas.zoom > 1.25 and not rect.isEmpty() and not engine.tone.needs_context(a)
                and not a['dehaze'] and not any(m['adjustments']['dehaze'] for m in edits['masks'])):
            left, top = max(0., -rect.x()/rect.width()), max(0., -rect.y()/rect.height())
            right = min(1., (w.canvas.width() - rect.x()) / rect.width())
            bottom = min(1., (w.canvas.height() - rect.y()) / rect.height())
            if right > left and bottom > top:
                view = left, top, right, bottom

        def worker():
            if self.active is draft:
                return draft.draw(edits, backend, width, final, flags, view)

        def ready(result):
            draft.running = False
            if self.active is not draft or result is None or w.loading or draft.source is not w.source:
                return
            image, overlay, region, elapsed = result
            draft.feedback(elapsed)
            # Continuous input must not starve the screen. A completed intermediate frame is
            # usable within this one gesture, never after release, a new photo or a mode change.
            if (not w.comparing and not w.split_check.isChecked() and not w.crop_active
                    and (region is None or rect == w.canvas.image_rect())
                    and final == w.final_view.isChecked() and
                    flags == (w.shadow_warning.isChecked(), w.highlight_warning.isChecked())):
                w.canvas.set_draft(image, overlay, region)
            if generation != w.generation:
                self.submit(draft)

        def failed(message):
            draft.failed = True
            draft.running = False
            log.warning('Transient preview skipped: %s', message)

        w.job(worker, ready, failed, priority=2)

    def released(self):
        self.slider = None
        if self.active is None:
            return
        self.active = None
        w = self.window
        self.pause()
        w.commit()
        w.timer.stop()
        w.render()
