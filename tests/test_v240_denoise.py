"""NAFNet SIDD. Exercise scheduling, precision labels and recovery."""
from pathlib import Path
import os
import threading

import numpy as np
import pytest
from lumen import restoration as rr


class FakeSession:
    def __init__(self, failure=None, cpu=False):
        self.failure = failure
        self.calls = 0
        self.cpu = cpu

    def get_inputs(self):
        return []

    def get_providers(self):
        cpu = self.cpu or self.failure == 'cpu' and self.calls > 1
        return ['CPUExecutionProvider' if cpu else 'DmlExecutionProvider']

    def run(self, _, inputs):
        self.calls += 1
        a = inputs['image']
        assert a.dtype == np.float32 and a.shape == (1, 3, 320, 320)
        if self.calls == 2:
            if self.failure == 'nan':
                return [np.full_like(a, np.nan)]
            if self.failure == 'size':
                return [a[:, :, 1:]]
            if self.failure == 'precision':
                return [a.astype(np.float16)]
            if self.failure == 'oom':
                raise RuntimeError('memory')
            if self.failure == 'cancel':
                raise InterruptedError()
        return [1-a]


def install(monkeypatch, failure=None, cpu=False):
    session = FakeSession(failure, cpu)
    monkeypatch.setattr(rr, '_nafnet_model', lambda gpu: (320, Path('trial.onnx')))
    monkeypatch.setattr(rr, '_nafnet_session', lambda p, gpu: session)
    monkeypatch.setenv('LUMEN_COMPUTE', 'dml')
    return session


@pytest.mark.parametrize('h,w', [(1, 1), (17, 39), (319, 320), (321, 321),
                                 (384, 611), (701, 511), (717, 847)])
def test_nafnet_fixed_grid_and_region(monkeypatch, h, w):
    model = install(monkeypatch)
    a = np.random.default_rng(240).random((h, w, 3), dtype=np.float32)
    calls = []
    y, label = rr.denoise(a, 70, noise_reference=0.02, progress=lambda i, n: calls.append((i,n)))
    assert 'BF16' in label and 'FP32' in label and 'Dml' in label
    assert calls[-1] == (model.calls, model.calls)
    if max(h,w) <= 320:
        assert model.calls == 1
    np.testing.assert_allclose(y, .3*a + .7*(1-a), atol=3e-7)
    roi = (w//3, h//5, max(1, w-1), h)
    patch, _ = rr.denoise(a, 70, noise_reference=.02, region=roi)
    np.testing.assert_array_equal(patch, y[roi[1]:roi[3],roi[0]:roi[2]])
    sy, sx, block = rr._fixed_tile(a, h//192*192, w//192*192, 320, 32, nafnet=True)
    assert sy % 16 == sx % 16 == 0 and block.shape == (320, 320, 3)


@pytest.mark.parametrize('error', ('size', 'nan', 'precision', 'cpu', 'oom'))
def test_nafnet_failed_pass_restarts_entire_image(monkeypatch, error):
    model = install(monkeypatch, error)
    class Legacy:
        def get_providers(self):
            return ['CPUExecutionProvider']
        def run(self, _, inputs):
            return [inputs['image']]
    monkeypatch.setattr(rr, 'session', lambda *a: Legacy())
    a = np.random.default_rng(19).random((343, 483, 3), dtype=np.float32)
    result, label = rr.denoise(a, 100, noise_reference=.02)
    assert model.calls == 2 and 'BF16' not in label and 'NAFNet' in label
    np.testing.assert_allclose(result, a, atol=3e-7)


def test_nafnet_cpu_and_blend(monkeypatch):
    sess = install(monkeypatch, cpu=True)
    a = np.zeros((81, 311, 3), np.float32)
    result, label = rr.denoise(a, 70, False, noise_reference=1/255)
    assert sess.calls == 1 and 'CPU' in label and 'BF16' in label
    np.testing.assert_allclose(result, .35, atol=1e-7)


def test_nafnet_bypass_error_and_cancel(monkeypatch):
    sess = install(monkeypatch, 'cancel')
    monkeypatch.setattr(rr, 'session', lambda *a: pytest.fail('Unexpected fallback'))
    a = np.zeros((337, 511, 3), np.float32)
    out, label = rr.denoise(a, 0, region=(8,10,14,28), noise_reference=.02)
    np.testing.assert_array_equal(out, a[10:28,8:14])
    assert sess.calls == 0 and 'BF16' not in label
    with pytest.raises(ValueError):
        rr.denoise(a, 70, region=(0,0,600,700), noise_reference=.01)
    with pytest.raises(InterruptedError):
        rr.denoise(a, 75, noise_reference=.02)
    flag = threading.Event()
    flag.set()
    with pytest.raises(InterruptedError):
        rr.denoise(a, 70, cancel=flag, noise_reference=.02)
    assert sess.calls == 2


@pytest.mark.skipif(os.name != 'nt', reason='Windows trial')
def test_available_model_selection(monkeypatch, tmp_path):
    monkeypatch.setattr(rr.ai_models, 'ASSETS', tmp_path)
    monkeypatch.delenv('LUMEN_NAFNET_BF16', raising=False)
    assert rr._nafnet_model(False) is None
    (tmp_path/'denoise').mkdir()
    for n in (320, 512):
        (tmp_path / 'denoise' / f'nafnet-bf16-{n}.onnx').touch()
    assert rr._nafnet_model(False)[0] == 320
    for gib, expected in ((0,320), (4,320), (8,512)):
        monkeypatch.setattr(rr.compute, 'preferred_adapter', lambda: (0, 'test', gib*2**30))
        assert rr._nafnet_model(True)[0] == expected
    monkeypatch.setenv('LUMEN_NAFNET_BF16', '0')
    assert rr._nafnet_model(True) is None
