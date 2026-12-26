"""Embedded-JPEG and camera metadata are read with one ExifTool call and reused.

Sony A7 V's lossy compressed RAW (and other formats LibRaw cannot open) is read through
ExifTool: every preview, culling view, 100 % view and develop open started ExifTool again, and
each extraction took two Perl processes.  ``exiftool_jpeg`` now asks for the metadata and the
JPEG in one process (``-j -b``) and caches the result by path, size and mtime; the camera
metadata read when a RAW is decoded is cached the same way, so decoding the full frame for
100 % views and exporting does not run ExifTool again for a photo already opened.
"""
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from lumen import previews, white_balance

BIG = b'\xff\xd8\xff\xe0' + b'B' * 400
SMALL = b'\xff\xd8\xff\xe0' + b'S' * 40


@pytest.fixture(autouse=True)
def _clean_caches():
    previews.clear_jpeg_cache()
    white_balance.clear_metadata_cache()
    yield
    previews.clear_jpeg_cache()
    white_balance.clear_metadata_cache()


def fake_exiftool(tmp_path):
    """A stand-in ExifTool that counts its invocations in ``fake.count`` beside the script.

    Arguments arrive over stdin like the real ``run_exiftool`` (``-@ -``): one UTF-8 argument
    per line, so Unicode paths survive on Windows."""
    script = tmp_path / 'fake-exiftool.py'
    script.write_text(r'''
import base64, json, os, pathlib, sys
count = pathlib.Path(__file__).with_suffix('.count')
number = int(count.read_text()) + 1 if count.exists() else 1
count.write_text(str(number))
if '-@' in sys.argv:
    arguments = sys.stdin.read().splitlines()
else:
    arguments = sys.argv[1:]
mode = os.environ.get('FAKE_EXIFTOOL', 'jpgs')
big = os.environ['FAKE_BIG'].encode('latin-1')
small = os.environ['FAKE_SMALL'].encode('latin-1')
if mode == 'metadata' or '-j' in arguments:
    if mode == 'metadata':
        tags = {'SourceFile': arguments[-1], 'Make': 'SONY', 'Model': 'ILCE-7M5',
                'ColorTemperature': 5200, 'LensModel': 'FE 24-70mm F2.8 GM II'}
    elif mode == 'fallback':
        tags = {'SourceFile': arguments[-1], 'Orientation': 6, 'JpgFromRawLength': len(big),
                'PreviewImageLength': len(small), 'DefaultCropSize': '7008 4672',
                'JpgFromRaw': '(Binary data %d bytes, use -b option to extract)' % len(big),
                'PreviewImage': '(Binary data %d bytes, use -b option to extract)' % len(small)}
    elif mode == 'nojpeg':
        tags = {'SourceFile': arguments[-1], 'Orientation': 6, 'DefaultCropSize': '7008 4672'}
    else:
        tags = {'SourceFile': arguments[-1], 'Orientation': 6, 'JpgFromRawLength': len(big),
                'PreviewImageLength': len(small), 'DefaultCropSize': '7008 4672',
                'JpgFromRaw': 'base64:' + base64.b64encode(big).decode('ascii'),
                'PreviewImage': 'base64:' + base64.b64encode(small).decode('ascii')}
    print(json.dumps([tags]))
else:
    sys.stdout.buffer.write(big if '-JpgFromRaw' in arguments else small)
''', encoding='utf-8')
    return script


def count(script):
    path = script.with_suffix('.count')
    return int(path.read_text()) if path.exists() else 0


def wire(monkeypatch, tmp_path, mode='jpgs'):
    script = fake_exiftool(tmp_path)
    monkeypatch.setattr(white_balance, 'exiftool', lambda: [sys.executable, str(script)])
    monkeypatch.setenv('FAKE_EXIFTOOL', mode)
    monkeypatch.setenv('FAKE_BIG', BIG.decode('latin-1'))
    monkeypatch.setenv('FAKE_SMALL', SMALL.decode('latin-1'))
    return script


def test_exiftool_jpeg_uses_one_call_and_caches_by_file(tmp_path, monkeypatch):
    script = wire(monkeypatch, tmp_path)
    raw = tmp_path / 'A7V0001.ARW'
    raw.write_bytes(b'sensor data')
    found = previews.exiftool_jpeg(raw)
    assert found == (BIG, 6, (7008, 4672))
    assert count(script) == 1
    # The culling view, 100 % view and develop open all ask again: served from memory.
    assert previews.exiftool_jpeg(raw) == found
    assert count(script) == 1
    # A changed file is read again.
    raw.write_bytes(b'sensor data, edited')
    assert previews.exiftool_jpeg(raw) == found
    assert count(script) == 2


def test_exiftool_jpeg_falls_back_for_exiftool_without_base64_json(tmp_path, monkeypatch):
    script = wire(monkeypatch, tmp_path, mode='fallback')
    raw = tmp_path / 'A7V0002.ARW'
    raw.write_bytes(b'sensor data')
    found = previews.exiftool_jpeg(raw)
    assert found == (BIG, 6, (7008, 4672))
    assert count(script) == 2          # metadata JSON, then the binary extraction


def test_exiftool_jpeg_returns_none_without_embedded_jpeg(tmp_path, monkeypatch):
    script = wire(monkeypatch, tmp_path, mode='nojpeg')
    raw = tmp_path / 'empty.ARW'
    raw.write_bytes(b'no preview')
    assert previews.exiftool_jpeg(raw) is None
    assert count(script) == 1


def test_unicode_and_spaced_path_reaches_exiftool_intact(tmp_path, monkeypatch):
    script = wire(monkeypatch, tmp_path)
    folder = tmp_path / '相册 旅行 2026'
    folder.mkdir()
    raw = folder / '-原片 #1.ARW'
    raw.write_bytes(b'sensor data')
    assert previews.exiftool_jpeg(raw) == (BIG, 6, (7008, 4672))
    assert white_balance.metadata(raw)[0]['SourceFile'] == str(raw.resolve())


def test_metadata_is_cached_until_the_file_changes(tmp_path, monkeypatch):
    script = wire(monkeypatch, tmp_path, mode='metadata')
    raw = tmp_path / 'A7V0003.ARW'
    raw.write_bytes(b'sensor data')
    tags, warning = white_balance.metadata(raw)
    assert warning == '' and tags['Model'] == 'ILCE-7M5' and tags['ColorTemperature'] == 5200
    assert count(script) == 1
    tags['Model'] = 'mutated'
    tags, warning = white_balance.metadata(raw)
    assert warning == '' and tags['Model'] == 'ILCE-7M5'      # cache returns a fresh copy
    assert count(script) == 1
    raw.write_bytes(b'sensor data, edited')
    white_balance.metadata(raw)
    assert count(script) == 2


def test_culling_view_loader_reads_neighbours_in_parallel(monkeypatch):
    from lumen import performance
    from lumen.cull_view import ViewLoader
    monkeypatch.setattr(performance, 'THREADS', 8)
    assert ViewLoader(None).pool.maxThreadCount() == 4
    monkeypatch.setattr(performance, 'THREADS', 1)
    assert ViewLoader(None).pool.maxThreadCount() == 2      # always two: current photo and a neighbour


def test_prefetch_decodes_neighbours_concurrently(tmp_path, monkeypatch):
    from lumen import performance, preview_cache
    monkeypatch.setattr(performance, 'THREADS', 8)
    store = preview_cache.PreviewCache(tmp_path / 'previews', limit=64)
    paths = []
    for i in range(3):
        path = tmp_path / f'P{i}.ARW'
        path.write_bytes(b'sensor data')
        paths.append(str(path))
    running = []
    peak = []
    gate = threading.Event()

    def slow_load(path):
        running.append(path)
        peak.append(len(running))
        gate.wait(5)
        running.remove(path)

    monkeypatch.setattr(store, 'load', slow_load)
    try:
        store.prefetch(paths)
        wait_until = time.monotonic() + 5
        while len(peak) < min(3, performance.THREADS) and time.monotonic() < wait_until:
            time.sleep(.01)
        assert max(peak) >= 2, 'neighbours decoded one after another'
        gate.set()
        wait_until = time.monotonic() + 5
        while running and time.monotonic() < wait_until:
            time.sleep(.01)
        assert not running
    finally:
        gate.set()
        store.close()


def test_concurrent_views_of_one_photo_decode_once(tmp_path, monkeypatch):
    from PIL import Image
    from lumen import preview_cache
    store = preview_cache.PreviewCache(tmp_path / 'previews', limit=64)
    path = tmp_path / 'view.png'
    Image.new('RGB', (320, 240), 'teal').save(path)
    calls = []
    original = previews.camera_view
    gate = threading.Event()

    def slow_camera_view(p, long_edge=None):
        calls.append(p)
        gate.wait(5)
        return original(p, long_edge)

    monkeypatch.setattr(previews, 'camera_view', slow_camera_view)
    try:
        with ThreadPoolExecutor(2) as pool:
            first = pool.submit(store.view, str(path))
            second = pool.submit(store.view, str(path))
            wait_until = time.monotonic() + 5
            while not calls and time.monotonic() < wait_until:
                time.sleep(.01)
            time.sleep(.1)                  # the second request reaches the in-flight view meanwhile
            gate.set()
            a, b = first.result(5), second.result(5)
        assert len(calls) == 1
        np.testing.assert_array_equal(a, b)
    finally:
        gate.set()
        store.close()
