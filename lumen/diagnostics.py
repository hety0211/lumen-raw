"""Portable-package smoke test: python main.py --smoke-test sample.ARW output_dir."""

def try_empty_controls(w):
    for i, name in enumerate(w.tab_keys):
        enabled = name in ('basic', 'color', 'details', 'masks', 'effects', 'retouch')
        assert w.tabs.widget(i).widget().isEnabled() == enabled
    assert not w.menu_export.isEnabled() and not any(b.isEnabled() for b in w.ai_mask_buttons)
    w.show_tab('basic')
    w.controls['exposure'].slider.setValue(20)
    w.show_tab('masks')
    w.add_mask('brush')
    assert w.edits['adjustments']['exposure'] and w.selected_mask()
    assert not w.documents and len(w.history.items) == 1


def verify_empty_reset(w):
    assert w.source is not None and w.current_mask == -1
    assert not w.edits['masks'] and w.edits['adjustments']['exposure'] == 0
    assert w.canvas.tool == 'view' and len(w.history.items) == 1


def run(source, output):
    import os
    os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
    import json
    import traceback
    from pathlib import Path
    destination = Path(output)
    destination.mkdir(parents=True, exist_ok=True)
    # 2.0.0: the smoke test's photo library and preview cache are its own, never the user's.
    os.environ.setdefault('LUMEN_LIBRARY', str(destination / 'library.db'))
    os.environ.setdefault('LUMEN_PREVIEW_CACHE', str(destination / 'previews'))
    os.environ.setdefault('LUMEN_CATALOG', str(destination / 'catalog.jsonl'))
    report = {}
    try:
        import copy
        import numpy as np
        from PySide6.QtWidgets import QApplication
        from .app import MainWindow, STYLE
        from . import engine, model, compute
        import time
        app = QApplication.instance() or QApplication([])
        app.setStyle('Fusion')
        app.setStyleSheet(STYLE)
        w = MainWindow()
        w.show()
        def settle():
            deadline = time.monotonic() + 40
            while w.loading or w.render_running or w.timer.isActive() or w.jobs:
                app.processEvents()
                time.sleep(.01)
                if time.monotonic() > deadline:
                    raise TimeoutError('Desktop diagnostics timed out')
            app.processEvents()
        try_empty_controls(w)
        w.open_path(str(Path(source).resolve()))
        settle()
        verify_empty_reset(w)
        report['empty_reset'] = True
        before = w.rendered
        slider = w.controls['exposure'].slider
        slider.setSliderDown(True)
        slider.setValue(10)
        settle()
        assert w.canvas.draft is not None and w.rendered is before
        slider.setSliderDown(False)
        settle()
        assert w.canvas.draft is None and w.rendered is not before and len(w.history.items) == 2
        w.undo(-1)
        settle()
        assert w.edits['adjustments']['exposure'] == 0
        report['interactive_preview'] = True
        w.choose_preset(0)
        w.preset_list.setCurrentRow(0)
        settle()
        w.add_snapshot('自然风光 · 初稿')
        w.grab().save(str(destination / 'interface.png'))
        w.show_tab('color');w.tabs.widget(w.tab_index('color')).ensureWidgetVisible(w.curve)
        w.curve.set_output(60, 72)
        w.curve.set_output(190, 205)
        settle()
        app.processEvents()
        w.grab().save(str(destination / 'curves.png'))
        w.show_tab('color');w.tabs.widget(w.tab_index('color')).ensureWidgetVisible(w.wheels['shadows'])
        w.set_wheel('shadows', 210., 20.)
        w.set_wheel('highlights', 40., 25.)
        settle()
        w.grab().save(str(destination / 'grading.png'))
        w.split_check.setChecked(True)
        app.processEvents()
        w.grab().save(str(destination / 'compare.png'))
        w.split_check.setChecked(False)
        w.show_tab('masks')
        w.add_mask('radial')
        w.selected_mask()['adjustments']['exposure'] = .3
        w.refresh()
        app.processEvents()
        w.grab().save(str(destination / 'masks.png'))
        w.add_mask('luminance')
        w.range_value('low', 65)
        w.selected_mask()['adjustments']['highlights'] = -30
        w.changed()
        settle()
        w.grab().save(str(destination / 'luminance.png'))
        w.show_tab('retouch')
        w.add_retouch(dict(kind='heal', points=[[.2,.8]], radius=.008, erase=False))
        w.add_retouch(dict(kind='clone', points=[[.8,.75]], radius=.012, offset=[-.05,0], erase=False))
        settle()
        w.grab().save(str(destination / 'retouch.png'))
        from .enhance_dialog import ExportDialog
        dialog = ExportDialog(w, w.source_path, True)
        dialog.show()
        dialog.preview()
        settle()
        if dialog.after.pixmap() is None:
            raise RuntimeError('Real neural preview failed: ' + dialog.status.text())
        dialog.grab().save(str(destination / 'enhance.png'))
        report['enhance'] = dialog.status.text()
        dialog.reject()
        w.show_tab('basic')
        page = w.tabs.widget(w.tab_index('basic'))
        page.verticalScrollBar().setValue(page.verticalScrollBar().maximum())
        app.processEvents()
        w.grab().save(str(destination / 'white-balance.png'))
        report['natural_language'] = natural_language(w, app, settle, destination)
        report['lens'] = lens_corrections(w, app, settle, destination)
        report['languages'] = languages()
        report['library'] = library_and_culling(w, app, source, destination)
        report['models'] = models_load()
        report['updates'] = update_check(destination)
        report['location'] = location_check(w, app, destination)
        report['video'] = video_encoding(destination)
        model.save_project(destination / 'smoke.lumen', source, w.edits, w.snapshots)
        engine.export_image(destination / 'smoke.tif', w.rendered)
        report.update(ok=True, info=w.info, preview_shape=w.rendered.shape, backend=w.backend.name,
                      compute=dict(zip(('provider','device','detail','warning'), compute.state.snapshot())),
                      finite=bool(np.isfinite(w.rendered).all()), qt='rendered', raw='decoded', tiff='exported')
        w.saved_edits = copy.deepcopy(w.edits)
        w.saved_snapshots = copy.deepcopy(w.snapshots)
        w.timer.stop()
        w.close()
        app.processEvents()
    except Exception:
        report.update(ok=False, error=traceback.format_exc())
    (destination / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    return 0 if report.get('ok') else 1


def lens_corrections(w, app, settle, destination):
    """1.5.1: bundled lensfun database, the photo's profile (or a fixed one) and a corrected render."""
    import numpy as np
    from . import lens
    db = lens.database()
    if not db.lenses:
        raise RuntimeError('lens database missing')
    w.commit()
    match = w.lens_match()
    if not match or not match.get('lens'):
        # Synthetic or unknown samples: exercise the renderer with a fixed profile.
        w.edits['lens']['manual'] = dict(maker='Nikon', model='Nikkor Z 14-24mm f/2.8 S')
        w.info['lens_match'] = dict(match or {}, focal=14, aperture=4, crop=1.)
    before = w.rendered.copy()
    w.show_tab('details')
    w.lens_section.set_expanded(True)
    w.lens_enable.setChecked(True)
    settle()
    if w.edits['lens']['profile'] is None or np.array_equal(before, w.rendered):
        raise RuntimeError('lens correction not applied: ' + w.lens_status.text())
    w.tabs.widget(w.tab_index('details')).ensureWidgetVisible(w.lens_enable)
    app.processEvents()
    w.grab().save(str(destination / 'lens.png'))
    profile = w.edits['lens']['profile']
    result = dict(lenses=len(db.lenses), cameras=len(db.cameras), match=match, profile=profile.get('label'),
                  focal=profile.get('focal'), crop=profile.get('crop'),
                  has=[k for k in ('distortion', 'tca', 'vignetting') if profile.get(k)])
    w.undo(-1)
    settle()
    return result


def video_encoding(destination):
    """2.0.0: PyAV and its FFmpeg libraries are bundled: a short H.264 clip on the CPU encoder, and
    the encoder the graphics card would use."""
    import numpy as np
    import av
    from . import timelapse
    path = destination / 'timelapse-check.mp4'
    encoder = timelapse.Encoder(path, 'h264', (128, 96), 30, mbps=8, hardware=False)
    for level in (.2, .5, .8):
        encoder.write(np.full((96, 128, 3), level, np.float32))
    encoder.close()
    with av.open(str(path)) as container:
        frames = sum(1 for _ in container.decode(container.streams.video[0]))
    if frames != 3:
        raise RuntimeError(f'video check decoded {frames} frames')
    hardware = timelapse.Encoder(destination / 'timelapse-hardware.mp4', 'h264', (256, 144), 30, mbps=8, hardware=True)
    codec = hardware.codec
    hardware.abort()
    return dict(frames=frames, cpu='libx264', hardware=codec, ffmpeg=av.ffmpeg_version_info)


def models_load():
    """2.0.0: every bundled model opens in ONNX Runtime (a truncated file once reached a package).
    2.1.1: the models this version lists (``ai_models``), wherever they are kept."""
    from . import ai_models, performance
    ort = performance.onnxruntime()
    data = ai_models.manifest()
    names = sorted(data['models']) if data else sorted(p.name for p in ai_models.SOURCE.glob('*.onnx'))
    loaded = {}
    for name in names:
        path = ai_models.path(name)
        if path.stat().st_size < 64 * 1024:
            raise RuntimeError(f'{path.name} is only {path.stat().st_size} bytes')
        session = ort.InferenceSession(str(path), providers=['CPUExecutionProvider'])
        loaded[name] = [i.name for i in session.get_inputs()]
        del session
    if len(loaded) < 15:
        raise RuntimeError(f'only {len(loaded)} models bundled: {sorted(loaded)}')
    return {name: inputs for name, inputs in loaded.items()}


def location_check(w, app, destination):
    """2.1.2: the bundled map renders, the picker window works, a position goes into an XMP sidecar
    and back through the bundled ExifTool, the border draws the pin; the feed signature check and
    the ICC input decoder work in the package."""
    import numpy as np
    from PIL import Image
    from . import geo, icc, icc_input, signing, watermark, world_map
    from .location_dialog import LocationDialog
    if not world_map.available():
        raise RuntimeError('offline map missing')
    view = world_map.clamp(world_map.View(geo.to_world(30.6, 104.0), 6, 320, 200))
    if tuple(world_map.Renderer('light').render(view)[100, 160]) != world_map.COLORS['light']['land']:
        raise RuntimeError('offline map renders wrongly')
    found = world_map.search('上海', 'zh_CN')
    if not found:
        raise RuntimeError('map search found nothing')
    dialog = LocationDialog(w, 'smoke.png')
    dialog.resize(900, 640)
    dialog.show()
    dialog.set_position((found[0][1].lat, found[0][1].lon))
    dialog.map.show_position(dialog.position, 9.)
    app.processEvents()
    dialog.grab().save(str(destination / 'location.png'))
    dialog.close()
    photo = destination / 'location-smoke.png'
    Image.fromarray(np.full((16, 16, 3), 128, np.uint8)).save(photo)
    errors = geo.write(photo, (31.2304, 121.4737))
    if errors or geo.sidecar_position(photo) != (31.2304, 121.4737):
        raise RuntimeError(f'XMP sidecar position not written: {errors}')
    settings = dict(watermark.defaults(), enabled=True, fields=['date', 'location'])
    border = watermark.apply(np.full((400, 600, 3), .5, np.float32), settings,
                             dict(date='2026-10-28 12:00:00', latitude='31.230400', longitude='121.473700'))
    if not np.any(np.all(np.abs(np.round(border * 255) - watermark.PIN) < 30, axis=2)):
        raise RuntimeError('the border has no pin')
    seed = bytes.fromhex('9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60')
    if not signing.verify(signing.public_key(seed), b'smoke', signing.sign(seed, b'smoke')):
        raise RuntimeError('signature check failed')
    if icc_input.read(icc.profile('p3')) is None:
        raise RuntimeError('ICC input failed')
    return dict(map_places=len(world_map.places()), search=found[0][0], sidecar='written', pin='drawn')


def update_check(destination):
    """2.1.1: the update feed and a verified, resumable download through the frozen urllib / TLS
    stack (a feed and an installer served on this machine)."""
    import hashlib
    import json
    import os
    import ssl
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from . import ai_models, downloads, updates
    ssl.create_default_context()          # a patched ssl.py once broke every request of a package
    payload = os.urandom(300_000)
    files = {}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_GET(self):
            body = files.get(self.path)
            if body is None:
                self.send_error(404)
                return
            start = int(self.headers['Range'].split('=')[1].rstrip('-')) if self.headers.get('Range') else 0
            self.send_response(206 if start else 200)
            self.send_header('Content-Length', str(len(body) - start))
            self.end_headers()
            self.wfile.write(body[start:])

    server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f'http://127.0.0.1:{server.server_address[1]}/'
    package = dict(url=base + 'LumenRAW-99.0.0-Update.exe', bytes=len(payload), sha256=hashlib.sha256(payload).hexdigest())
    entry = dict(version='99.0.0', notes={'en': 'smoke'}, update=package)
    files['/LumenRAW-99.0.0-Update.exe'] = payload
    files['/lumen-update.json'] = json.dumps(dict(format=1, version='99.0.0', windows=entry, macos=entry)).encode('utf-8')
    previous = os.environ.get('LUMEN_UPDATE_FEED')
    os.environ['LUMEN_UPDATE_FEED'] = base + 'lumen-update.json'
    try:
        update = updates.check()
        if update is None or update.version != '99.0.0' or not updates.trusted(package['url']):
            raise RuntimeError('update feed not read')
        target = destination / 'update-download.bin'
        part = target.with_name(target.name + '.part')
        part.write_bytes(payload[:100_000])              # an interrupted download continues
        downloads.fetch_verified(package['url'], target, package['bytes'], package['sha256'])
    finally:
        if previous is None:
            os.environ.pop('LUMEN_UPDATE_FEED', None)
        else:
            os.environ['LUMEN_UPDATE_FEED'] = previous
        server.shutdown()
        server.server_close()
    return dict(feed=update.version, mode=updates.mode(), downloaded=target.stat().st_size, tls=ssl.OPENSSL_VERSION,
                models=ai_models.status())


def library_and_culling(w, app, source, destination):
    """2.0.0: the library catalog (SQLite, ExifTool index), the preview cache, the face models of
    the culling hints, the grid and the culling view."""
    import time
    from . import culling, preview_cache
    db = w.library_db
    db.add([source])
    db.index_all(w.catalog)
    row = db.record(source)
    if row is None or row['indexed'] != 1:
        raise RuntimeError('library index failed')
    analyser = culling.faces()
    if analyser is None:
        raise RuntimeError('face models missing')
    started = time.perf_counter()
    view = w.previews.view(source)
    result = culling.analyse(view)
    analysed = time.perf_counter() - started
    db.set_analysis(row['id'], result)
    if result['sharpness'] is None or result['faces'] is None:
        raise RuntimeError(f'culling analysis incomplete: {result}')
    w.previews.flush()
    started = time.perf_counter()
    cache = preview_cache.PreviewCache(w.previews.root, limit=1024)
    cached = cache.cached(source)
    reread = time.perf_counter() - started
    cache.close()
    if cached is None:
        raise RuntimeError('preview cache empty after opening the photo')
    w.set_mode('library')
    w.refresh_sources()
    w.refresh_library_grid()
    for _ in range(100):
        app.processEvents()
        time.sleep(.02)
    w.grab().save(str(destination / 'library.png'))
    w.select_library_path(row['path'])
    w.start_culling()
    for _ in range(100):
        app.processEvents()
        time.sleep(.02)
    if w.cull_window is None:
        raise RuntimeError('culling view did not open')
    w.cull_window.grab().save(str(destination / 'culling.png'))
    w.cull_window.close()
    w.set_mode('develop')
    app.processEvents()
    return dict(photos=db.count(), captured=row['captured'], camera=row['model'], view=list(view.shape),
                sharpness=round(result['sharpness'], 1), faces=result['faces'], analysis_ms=round(analysed * 1000),
                cached_preview_ms=round(reread * 1000), cache_bytes=w.previews.total_bytes())


def languages():
    """1.5.1: every interface catalog is bundled and complete."""
    from . import i18n
    counts = {code: len(i18n._load(code)) for code in i18n.CODES if code != i18n.SOURCE}
    if min(counts.values()) < 800:
        raise RuntimeError(f'interface catalogs incomplete: {counts}')
    from PySide6.QtCore import QLocale
    return dict(current=i18n.language(), catalogs=counts, restart=i18n.tr_in('en', '立即重新启动'),
                system=i18n.system_language(), macos=i18n.macos_languages(), qt=QLocale.system().uiLanguages())


def natural_language(w, app, settle, destination):
    """1.5.0: speech model (when downloaded, 1.8.0), Qt Multimedia, TLS and one edit through a local
    OpenAI-style server."""
    import json
    import ssl
    import threading
    import time
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    import numpy as np
    from PySide6.QtMultimedia import QMediaDevices
    from . import nl_edit, speech
    reply = json.dumps({'explanation': '冒烟测试', 'adjustments': {'exposure': .25, 'vibrance': 15},
                        'masks': [{'region': 'top', 'adjustments': {'highlights': -20}}]})

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_POST(self):
            self.rfile.read(int(self.headers['Content-Length']))
            body = json.dumps({'choices': [{'message': {'content': reply}}]}).encode('utf-8')
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    # 1.8.0: packages download the speech model on first use; test it when this machine has it.
    started = time.monotonic()
    folder = speech.model_folder()
    text = speech.transcribe((np.random.default_rng(0).standard_normal(16000) * 30).astype(np.int16)) if folder else None
    recognizer = round(time.monotonic() - started, 2) if folder else None
    server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        w.nl_settings = nl_edit.default_settings()
        w.nl_settings.update(provider='local', timeout=20)
        w.nl_settings['providers']['local'].update(base_url=f'http://127.0.0.1:{server.server_address[1]}/v1', model='smoke')
        w.library_tabs.setCurrentIndex(1)
        w.nl_send('整体提亮一点')
        deadline = time.monotonic() + 30
        while w.nl_busy:
            app.processEvents()
            time.sleep(.01)
            if time.monotonic() > deadline:
                raise TimeoutError('natural-language request timed out')
        settle()
        if w.edits['adjustments']['exposure'] != .25 or w.edits['masks'][-1]['kind'] != 'linear':
            raise RuntimeError('natural-language edit not applied: ' + w.nl_status.text())
        w.grab().save(str(destination / 'natural-language.png'))
    finally:
        server.shutdown()
        server.server_close()
    return dict(speech_model=str(folder / speech.MODEL_NAME) if folder else None, speech_seconds=recognizer,
                speech_text=text, speech_download_mb=speech.download_megabytes(),
                microphones=[d.description() for d in QMediaDevices.audioInputs()],
                tls=ssl.OPENSSL_VERSION, status=w.nl_status.text())
