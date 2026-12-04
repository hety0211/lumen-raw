"""2.3.3: more RAW formats the built-in LibRaw already decodes, monochrome sensors, upright previews.

LUMEN only opened the extensions it listed, so Pentax PEF, Samsung SRW, Leica RWL, Hasselblad
3FR / FFF, Phase One IIQ, Leaf MOS, Mamiya MEF, Epson ERF, Minolta MRW and Kodak DCR / KDC were
skipped even though LibRaw decodes them.  Checking them found two faults: a monochrome sensor
(Pentax K-3 Mark III Monochrome) failed in the colour conversion, and Phase One / Leaf previews,
stored upright already, were turned sideways a second time.  Sigma X3F (wrong colours), GoPro GPR
and ARRI (LibRaw cannot decode them) stay out.  Samples from raw.pixls.us in
``LUMEN_SAMPLES/formats/<ext>``.
"""
import io
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from lumen import engine, previews

SAMPLES = Path(os.environ.get('LUMEN_SAMPLES', 'E:/LumenSamples')) / 'formats'
NEW = ['.pef', '.srw', '.rwl', '.3fr', '.fff', '.iiq', '.mos', '.mef', '.erf', '.mrw', '.dcr', '.kdc']
ONE_PER_FORMAT = [
    'pef/Pentax_-_K-1_Mark_II_-_14bit_3_2_.PEF', 'srw/Samsung_-_NX3300_-_12bit_3_2_.SRW',
    'rwl/Leica_-_D-Lux_7_-_4_3.RWL', '3fr/Hasselblad_-_X2D_100C_-_16bit_4_3_.3FR',
    'fff/Hasselblad_-_X1D_II_50C_-_16bit_4_3_.fff', 'iiq/Phase_One_-_P45_-_IIQ_L_4_3_.IIQ',
    'mos/Leaf_-_Aptus_75.MOS', 'mef/Mamiya_-_ZD.MEF', 'erf/Epson_-_R-D1x_-_12bit_3_2_.ERF',
    'mrw/Minolta_-_DiMAGE_A2_-_4_3.MRW', 'dcr/Kodak_-_DCS_Pro_14nx_-_12bit_3_2_.DCR',
    'kdc/Kodak_-_EasyShare_Z990_-_NAN.KDC']
MONO = SAMPLES / 'pef' / 'Pentax_-_K-3_Mark_III_Monochrome_-_14bit_3_2_.PEF'
UPRIGHT_PREVIEWS = ['iiq/Phase_One_-_P25_-_IIQ_L_4_3_.IIQ', 'mos/Leaf_-_Aptus_22_-_16bit_4_3_.mos',
                    'mos/Leaf_-_Aptus_75.MOS']


def need(path):
    if not path.exists():
        pytest.skip(f'{path.name} not available')


def test_new_extensions_are_photos_everywhere():
    from lumen import commands, library_db, library_view
    for ext in NEW:
        assert ext in engine.RAW_EXTENSIONS and ext in commands.SUPPORTED
        assert '*' + ext in engine.RAW_FILTER and '*' + ext in engine.PHOTO_FILTER
        assert ext in library_db.extensions()
        assert library_view.file_format({'path': 'x' + ext.upper()}) == 'raw'
    for ext in ('.x3f', '.gpr', '.ari'):
        assert ext not in engine.RAW_EXTENSIONS


@pytest.mark.parametrize('name', ONE_PER_FORMAT)
def test_each_new_format_decodes(name):
    path = SAMPLES / name
    need(path)
    rgb, info = engine.load_image(path)
    assert info['raw'] is True and rgb.ndim == 3 and rgb.shape[2] == 3
    assert np.isfinite(rgb).all() and .005 < float(rgb.mean()) < .9
    # Upright like the RAW's own size, and the camera preview the library shows agrees.
    assert (rgb.shape[1] >= rgb.shape[0]) == (info['width'] >= info['height'])
    view = previews.embedded_view(path, 400)
    assert view is not None and (view[0].shape[1] >= view[0].shape[0]) == (info['width'] >= info['height'])
    assert info['develop']['mode'] == 'camera'


def test_monochrome_sensor_opens_grey_and_linear():
    need(MONO)
    rgb, info = engine.load_image(MONO)
    assert info['raw'] is True and (info['width'], info['height']) == (6224, 4160)
    assert max(rgb.shape[:2]) == 1600 and rgb.shape[2] == 3
    np.testing.assert_array_equal(rgb[..., 0], rgb[..., 1])
    np.testing.assert_array_equal(rgb[..., 0], rgb[..., 2])
    # As-shot gains are 0 for the one channel: decoded without white balance, not black.
    assert .1 < float(rgb.mean()) < .6
    assert info['white_balance'].get('camera_kelvin') is None
    full, _ = engine.load_image(MONO, preview_limit=None)
    assert full.shape == (4160, 6224, 3)
    assert abs(float(full.mean()) - float(rgb.mean())) < .01


def fake(width, height, flip):
    return SimpleNamespace(sizes=SimpleNamespace(width=width, height=height, flip=flip))


def test_thumb_flip_only_skips_previews_that_are_upright_already():
    # Phase One P25: portrait sensor turned by flip 6, landscape preview stored upright.
    assert previews.thumb_flip(fake(4096, 5455, 6), (300, 220)) == 0
    # A camera held upright: sensor-oriented preview, turned like the RAW.
    assert previews.thumb_flip(fake(6000, 4000, 6), (1616, 1080)) == 6
    assert previews.thumb_flip(fake(6000, 4000, 5), (1616, 1080)) == 5
    assert previews.thumb_flip(fake(6000, 4000, 3), (1616, 1080)) == 3
    assert previews.thumb_flip(fake(6000, 4000, 0), (1616, 1080)) == 0
    assert previews.thumb_flip(fake(4000, 4000, 6), (500, 500)) == 6       # square: nothing to tell


def jpeg(width, height, orientation):
    exif = Image.Exif()
    exif[0x0112] = orientation
    out = io.BytesIO()
    Image.new('RGB', (width, height), (90, 120, 150)).save(out, 'JPEG', exif=exif)
    return out.getvalue()


def test_jpeg_view_ignores_a_sideways_tag_on_an_upright_preview():
    data = jpeg(332, 244, 6)
    assert previews.jpeg_view(data, None).shape[:2] == (332, 244)                       # tag followed
    assert previews.jpeg_view(data, None, upright=(6666, 4992)).shape[:2] == (244, 332)  # Leaf MOS
    assert previews.jpeg_view(data, None, upright=(4992, 6666)).shape[:2] == (332, 244)  # portrait photo
    assert previews.jpeg_view(jpeg(332, 244, 3), None, upright=(6666, 4992)).shape[:2] == (244, 332)


@pytest.mark.parametrize('name', UPRIGHT_PREVIEWS)
def test_phase_one_and_leaf_previews_upright(name):
    path = SAMPLES / name
    need(path)
    import rawpy
    with rawpy.imread(str(path)) as raw:
        width, height = previews.upright_size(raw)
        library = previews.libraw_preview(raw)
    assert width > height
    view, _ = previews.embedded_view(path, 400)
    assert view.shape[1] > view.shape[0] and library.shape[1] > library.shape[0]
