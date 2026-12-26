"""Sensor decode and SR contracts of the 2.4.0 Windows release."""
from pathlib import Path
import os
import threading

import numpy as np
import pytest

from lumen import engine, raw_snapshot, restoration as rr, timelapse


class Model:
    def __init__(self, scale, mode='ok'):
        self.scale = scale
        self.mode = mode
        self.calls = 0

    def get_inputs(self):
        return []

    def get_providers(self):
        cpu = self.mode == 'cpu' or (self.mode == 'late_cpu' and self.calls >= 2)
        return ['CPUExecutionProvider' if cpu else 'DmlExecutionProvider']

    def run(self, _, inputs):
        x = inputs['image']
        self.calls += 1
        if self.mode == 'oom':
            raise RuntimeError('device allocation failed')
        if self.mode == 'cancel':
            raise InterruptedError()
        out = x.repeat(self.scale, axis=2).repeat(self.scale, axis=3)
        if self.mode == 'nan' and self.calls == 2:
            out[0, 0, 0, 0] = np.nan
        return [out]


def install(monkeypatch, scale, mode='ok'):
    model = Model(scale, mode)
    monkeypatch.setattr(rr, '_mixed_model', lambda scale, cuda: (128, 'mixed') if cuda else None)
    monkeypatch.setattr(rr, '_mixed_session', lambda path: model)
    return model


@pytest.mark.parametrize('scale', (2, 4))
@pytest.mark.parametrize('h,w', [(1, 1), (35, 61), (167, 215), (136, 256)])
def test_fixed_window_covers_edges_and_preview(monkeypatch, scale, h, w):
    model = install(monkeypatch, scale)
    x = np.random.default_rng(55).random((h, w, 3), dtype=np.float32)
    calls = []
    y, label = rr.super_resolution(x, scale, progress=lambda d, t: calls.append((d, t)))
    assert 'FP16' in label and calls[-1] == (model.calls, model.calls)
    assert np.allclose(y, x.repeat(scale, axis=0).repeat(scale, axis=1), atol=2e-7)
    x0, y0 = w//3, h//3
    roi, _ = rr.super_resolution(x, scale, region=(x0, y0, w, h))
    assert np.array_equal(roi, y[y0*scale:, x0*scale:])
    for offset in range(0, w, 32):
        sy, sx, patch = rr._fixed_tile(x, 0, offset, 128, 32)
        assert sx%2 == sy%2 == 0 and patch.shape == (128, 128, 3)


@pytest.mark.parametrize('error', ('oom', 'nan', 'cpu', 'late_cpu'))
def test_entire_frame_falls_back(monkeypatch, error):
    trial = install(monkeypatch, 2, error)
    legacy = Model(4)
    monkeypatch.setattr(rr, 'session', lambda *args: legacy)
    x = np.random.default_rng(18).random((83, 129, 3), dtype=np.float32)
    out, label = rr.super_resolution(x)
    assert legacy.calls and 'FP16' not in label
    assert not trial.calls if error == 'cpu' else trial.calls > 0
    assert np.allclose(out, x.repeat(2, axis=0).repeat(2, axis=1), atol=2e-7)


def test_interruption_never_starts_a_second_model(monkeypatch):
    model = install(monkeypatch, 2, 'cancel')
    monkeypatch.setattr(rr, 'session', lambda *a: pytest.fail('unwanted retry'))
    x = np.zeros((101, 129, 3), np.float32)
    with pytest.raises(InterruptedError):
        rr.super_resolution(x)
    stop = threading.Event()
    stop.set()
    with pytest.raises(InterruptedError):
        rr.super_resolution(x, cancel=stop)
    assert model.calls == 1
    with pytest.raises(ValueError):
        rr.super_resolution(x, region=(0, 0, 130, 101))


def test_cpu_never_selects_mixed(monkeypatch):
    monkeypatch.setattr(rr, '_mixed_session', lambda *a: pytest.fail('GPU not requested'))
    monkeypatch.setattr(rr, 'session', lambda *a: Model(4))
    monkeypatch.setenv('LUMEN_COMPUTE', 'cpu')
    assert rr._mixed_model(2, True) is None
    image, name = rr.super_resolution(np.ones((21, 25, 3), np.float32), cuda=False)
    assert image.shape == (42, 50, 3) and 'FP16' not in name


SAMPLES = Path(os.getenv('LUMEN_SAMPLES', 'samples'))


@pytest.mark.skipif(os.name != 'nt' or not (raw_snapshot.FOLDER/'lumen_raw23.dll').exists(),
                    reason='private Windows decoder absent')
@pytest.mark.parametrize('pattern,decoder,size', [
    ('A7M5/full_compressed.ARW', 'Sony ARW6', (7008, 4672)),
    ('A7M5/full_compressed_HQ.ARW', 'Sony ARW6', (7008, 4672)),
    ('A7M5/apsc_compressed.ARW', 'Sony ARW6', (4608, 3072)),
    ('A7M5/apcs_compressed_hq.ARW', 'Sony ARW6', (4608, 3072)),
    ('Z50_2/*0061*.NEF', 'Nikon HE★', (5568, 3712)),
    ('Z50_2/*0062*.NEF', 'Nikon HE', (5568, 3712)),
    ('Z50_2/*0064*.NEF', 'Nikon HE★', (3712, 3712)),
    ('Z50_2/*0068*.NEF', 'Nikon HE', (5568, 3128)),
    ('Z5_2/*Star*.NEF', 'Nikon HE★', (6048, 4032)),
    ('Nikon_Z8_raw_high_efficiency*.NEF', 'Nikon HE★', (8256, 5504)),
])
def test_new_sensor_format(pattern, decoder, size):
    path = next(SAMPLES.glob(pattern), None)
    if not path:
        pytest.skip('missing sample')
    rgb, info = engine.load_image(path, 640)
    assert info['raw'] and not info.get('embedded') and info['raw_decoder'] == decoder
    assert (info['width'], info['height']) == timelapse.photo_size(path) == size
    assert info['camera_wb_gains'][1] > 0 and timelapse.camera_multipliers(path)
    assert rgb.dtype == np.float32 and np.isfinite(rgb).all() and rgb.std() > 0
    assert max(rgb.shape[:2]) == 640 and info['develop']


def test_unreadable_or_wrong_kind_has_no_sensor_frame(tmp_path):
    path = tmp_path/'坏样片.ARW'
    path.write_bytes(b'not a sensor file')
    assert raw_snapshot.open_sensor(path, True) is None
    for lossless in SAMPLES.glob('A7M5/*lossless.ARW'):
        assert raw_snapshot.header(lossless) is None
