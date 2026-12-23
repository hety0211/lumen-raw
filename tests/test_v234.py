"""2.3.4 regressions for Unicode paths, culling, portrait and GPU fallback."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from lumen import catalog, culling, engine, library_db, model, photo_metadata, portrait, tone, watermark, white_balance


def test_unicode_capture_data_across_library_border_and_export(tmp_path, monkeypatch):
    if not white_balance.exiftool():
        pytest.skip('ExifTool not installed')
    import tempfile
    folder = tmp_path / '相册 旅行'
    folder.mkdir()
    monkeypatch.setattr(tempfile, 'tempdir', str(folder))
    src = folder / '-原片 #1.jpg'
    exif = Image.Exif()
    exif[0x010F], exif[0x0110] = 'SONY', 'ILCE-6500'
    exif.get_ifd(0x8769)[0xA434] = 'E 16-70mm F4 ZA OSS'
    Image.new('RGB', (80, 64), 'teal').save(src, exif=exif)
    before = src.read_bytes()
    tags, warning = white_balance.metadata(src)
    assert not warning and tags['Model'] == 'ILCE-6500'
    assert library_db.read_tags([src])[str(src.resolve())]['Model'] == 'ILCE-6500'
    _, info = engine.load_image(src)
    assert watermark.rows({'fields': ['body', 'lens']}, info['photo'], hidden=('SONY',)) == [
        ('ILCE-6500', False), ('E 16-70mm F4 ZA OSS', False)]
    other = folder / '另一张.jpg'
    other.write_bytes(before)
    written, errors = catalog.write_xmp({str(p): dict(rating=i, label='red', flag='')
                                         for i, p in enumerate([src, other], 2)})
    assert written and not errors
    read = catalog.read_xmp([str(src), str(other)])
    assert [read[str(p)]['rating'] for p in (src, other)] == [2, 3]
    target = folder / '导出.jpg'
    Image.new('RGB', (32, 24), 'white').save(target)
    assert photo_metadata.copy_from(src, target) == ''
    assert white_balance.metadata(target)[0]['LensModel'] == tags['LensModel']
    assert src.read_bytes() == before
    assert not list(folder.glob('*.args'))


def test_argument_lines_are_indivisible():
    for char in ('\n', '\r', '\0'):
        with pytest.raises(ValueError):
            white_balance.run_exiftool(['unused'], ['path' + char + 'second line'])


def test_yunet_loaded_from_unicode_model_folder(tmp_path):
    from lumen import ai_models
    if not all(ai_models.available(n) for n in (culling.DETECTOR, culling.LANDMARKS)):
        pytest.skip('face models unavailable')
    data = tmp_path / '人脸检测 模型.onnx'
    data.write_bytes(Path(ai_models.path(culling.DETECTOR)).read_bytes())
    faces = culling.Faces(detector=data)
    assert faces.detect(np.zeros((240, 320, 3), np.uint8)) == []


def test_face_scan_retries_after_missing_or_failed_load(monkeypatch):
    from lumen import ai_models
    monkeypatch.setattr(culling, '_faces', None)
    monkeypatch.setattr(ai_models, 'available', lambda name: False)
    rgb = np.zeros((160, 160, 3), np.uint8)
    assert portrait.detect(rgb) is None
    monkeypatch.setattr(ai_models, 'available', lambda name: True)

    def broken():
        raise OSError('invalid model')

    monkeypatch.setattr(culling, 'Faces', broken)
    assert culling.faces() is None
    with pytest.raises(RuntimeError, match='模型加载失败'):
        portrait.detect(rgb)
    monkeypatch.setattr(culling, 'Faces', lambda: SimpleNamespace(detect=lambda image: []))
    assert portrait.detect(rgb) == []


def test_failed_landmarks_are_not_a_no_face_result():
    def failed(rgb, box):
        raise RuntimeError('model failed')
    analyser = SimpleNamespace(detect=lambda rgb: [(20, 20, 100, 100, .95, (42, 55), (89, 48))], landmarks=failed)
    with pytest.raises(RuntimeError, match='关键点检测失败'):
        portrait.detect(np.zeros((180, 180, 3), np.uint8), analyser)


@pytest.mark.parametrize('full', [False, True])
def test_culling_revision_and_late_read(tmp_path, full, monkeypatch):
    from lumen.cull_view import ViewLoader, qimage_of
    path = tmp_path / '选片.jpg'
    path.write_bytes(b'old')
    name = str(path)
    loader = ViewLoader(None)
    tasks = []
    monkeypatch.setattr(loader.pool, 'start', lambda task, priority: tasks.append(task))
    image = qimage_of(np.zeros((20, 30, 3), np.uint8))

    def finish(task):
        loader._loaded(name, image, full, task.ticket)

    assert loader.image(name, full) is None
    finish(tasks[-1])
    loader.pause()
    assert loader.image(name, full) is image and len(tasks) == 1
    path.write_bytes(b'replacement')
    assert loader.image(name, full) is None
    stale = tasks[-1]
    loader.clear()
    assert loader.image(name, full) is None
    finish(stale)
    assert loader.image(name, full) is None and len(tasks) == 3
    path.write_bytes(b'replaced while decoding')
    finish(tasks[-1])
    assert loader.image(name, full) is None and len(tasks) == 4
    finish(tasks[-1])
    assert loader.image(name, full) is image
    path.unlink()
    assert loader.image(name, full) is None
    loader.shutdown()


@pytest.mark.parametrize('fault', ['black', 'nan', 'inf'])
def test_bad_gpu_tile_is_recomputed_on_cpu(fault, monkeypatch):
    backend = engine.Backend('cpu')
    backend.use_dml = True
    edits = model.recipe()
    source = np.full((48, 64, 3), [.06, .009, .08], dtype=np.float32)
    spec = tone.spec(edits)
    expected = engine.Backend('cpu').fused(source, edits, spec)
    broken = expected.copy()
    broken[10:32, 4:26] = {'black': 0, 'nan': np.nan, 'inf': np.inf}[fault]
    monkeypatch.setattr(backend, '_run_graph', lambda *args: broken)
    actual = backend.fused(source, edits, spec)
    assert backend.warning and not backend.gpu_version2
    np.testing.assert_allclose(actual, expected, atol=1e-6)


def test_correct_black_pixels_do_not_disable_gpu(monkeypatch):
    edits = model.recipe()
    edits['adjustments']['contrast'] = 100.
    source = np.full((16, 24, 3), .002, np.float32)
    spec = tone.spec(edits)
    expected = engine.Backend('cpu').fused(source, edits, spec)
    assert expected.max() == 0
    backend = engine.Backend('cpu')
    backend.use_dml = True
    monkeypatch.setattr(backend, '_run_graph', lambda *args: expected)
    assert backend.fused(source, edits, spec) is expected and backend.gpu_version2
