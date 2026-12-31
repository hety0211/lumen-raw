"""Build and on-device contracts for the macOS 2.4.1 port."""
from pathlib import Path
import os
import sys
import shutil

import numpy as np
import pytest

from lumen import raw_snapshot, restoration, engine, previews, preview_cache


def test_apple_model_choice(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, 'platform', 'darwin')
    monkeypatch.setattr(restoration.ai_models, 'ASSETS', tmp_path)
    monkeypatch.setattr(restoration.compute, 'requested_mode', lambda: 'auto')
    for folder, names in [('super',['x2hs384','x2hs512','x4hs192']),
                          ('denoise',['nafnet-bf16-320','nafnet-bf16-512'])]:
        (tmp_path/folder).mkdir()
        for n in names:
            (tmp_path/folder/(n+'.onnx')).touch()
    standard = tmp_path / 'nafnet-sidd.onnx'
    standard.touch()
    monkeypatch.setattr(restoration.ai_models, 'path', lambda name: tmp_path / name)
    for mem, side, nside in [(4,384,320), (8,512,512)]:
        monkeypatch.setattr(restoration.compute, 'preferred_adapter', lambda: (0,'Apple GPU',mem*2**30))
        assert restoration._mixed_model(2,True)[0] == side
        assert restoration._mixed_model(4,True)[0] == 192
        assert restoration._nafnet_model(True) is None
        assert restoration._coreml_nafnet(True, (500,480,3)) == (nside, standard)
        assert restoration._coreml_nafnet(True, (200,310,3)) == (320, standard)
        assert restoration._coreml_nafnet(False, (500,480,3)) is None
    assert restoration._mixed_model(2, False) is None
    assert restoration._nafnet_model(False) is None
    monkeypatch.setattr(restoration.compute, 'preferred_adapter', lambda: None)
    assert restoration._mixed_model(4,True) is None
    assert restoration._nafnet_model(True) is None


@pytest.mark.skipif(sys.platform != 'darwin', reason='macOS bundle')
def test_arm64_bridge_and_unicode_path(tmp_path, monkeypatch):
    if not raw_snapshot.available():
        pytest.skip('Build the macOS bridge before running the sensor test')
    path = Path(os.getenv('LUMEN_SAMPLES','samples'))/'A7M5'/'full_compressed.ARW'
    if not path.is_file():
        pytest.skip('A7 V sample not present')
    sample=tmp_path/'黑白 夕暮れ.ARW'
    shutil.copyfile(path, sample)
    assert raw_snapshot.library_path().suffix == '.dylib'
    assert isinstance(raw_snapshot._filename(sample),bytes)
    original = raw_snapshot.sony_preview(sample)
    assert original is not None and original[0][:2] == b'\xff\xd8'
    jpeg = previews.jpeg_view(original[0], 400, original[1])
    assert max(jpeg.shape[:2]) == 400
    rgb,info = engine.load_image(sample, 640)
    assert np.isfinite(rgb).all() and info['raw_decoder']=='Sony ARW6'
    key = preview_cache.stamp(sample)[0]
    monkeypatch.setenv('LUMEN_RAW23','0')
    assert raw_snapshot.sony_preview(sample) is None
    assert preview_cache.stamp(sample)[0] != key
    assert raw_snapshot.header(sample) is None
