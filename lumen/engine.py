"""Float32 linear-light RAW pipeline, masks and optional GPU (DirectML / Metal / CUDA) processing.

Two process versions render a recipe (``edits['process']``, 1.6.0):

* 1 — the 1.0–1.5 pipeline, kept bit for bit for existing projects: the source is clipped to
  0–1, the develop curve comes first and exposure / tone sliders act on its result.
* 2 — scene-referred (``tone``): exposure, white balance and local shadows / highlights on the
  unclipped linear decode, the develop curve as tone map, gamut mapping and OkLCh colour
  (``color``).
"""
from __future__ import annotations
from contextlib import contextmanager
import hashlib
import json
import logging
import os
import sys
import colorsys
import threading
import weakref
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import NamedTuple
import cv2
import numpy as np
from PIL import Image, ImageCms, ImageOps
from .model import COLORS, RASTER_KINDS
from . import white_balance, retouch, develop, selection, dng, photo_metadata
from . import curves as tone_curves
from . import large_image, performance, compute, gpu_graphs, lens, color, tone, lut, portrait
from .i18n import tr

log = logging.getLogger(__name__)

RAW_EXTENSIONS = {'.arw', '.sr2', '.srf', '.dng', '.nef', '.nrw', '.crw', '.cr2', '.cr3', '.raf', '.rw2', '.raw', '.orf',
                  # 2.3.3: other formats the built-in LibRaw decodes, checked on raw.pixls.us samples
                  '.pef', '.srw', '.rwl', '.3fr', '.fff', '.iiq', '.mos', '.mef', '.erf', '.mrw', '.dcr', '.kdc'}
RAW_FILTER = ('Sony (*.arw *.sr2 *.srf);;Canon (*.crw *.cr2 *.cr3);;Nikon (*.nef *.nrw);;Fujifilm (*.raf);;'
              'Panasonic (*.rw2 *.raw);;Olympus / OM System (*.orf);;Pentax (*.pef);;Samsung (*.srw);;Leica (*.rwl *.dng);;'
              'Hasselblad (*.3fr *.fff);;Phase One / Leaf / Mamiya (*.iiq *.mos *.mef);;'
              'Epson / Minolta / Kodak (*.erf *.mrw *.dcr *.kdc);;DNG (*.dng)')
PHOTO_FILTER = tr('图片与工程 (') + ' '.join('*'+x for x in sorted(RAW_EXTENSIONS)) + ' *.jpg *.jpeg *.png *.tif *.tiff *.lumen *.lumenalbum);;' + RAW_FILTER + tr(';;所有文件 (*)')
MAX_EXPORT_PIXELS = large_image.MAX_PIXELS
Image.MAX_IMAGE_PIXELS = MAX_EXPORT_PIXELS

# Check this before opening a NEF with 0.22. Some unlisted bodies report corrupt
# pixels instead of an unsupported compression. The preview decoder verifies the stream.
NIKON_HIGH_EFFICIENCY = {13, 14}

# XYZ (D65) → camera matrices × 10000, keyed by EXIF Model, for bodies the bundled LibRaw 0.22
# has no colour data for; without one it returns camera RGB unconverted (washed-out colours).
# Values from rawspeed's cameras.xml (Adobe's) (1.5.2).
CAMERA_MATRICES = {
    'NIKON Z50_2': (11640, -4829, -1079, -5107, 13006, 2325, -972, 1711, 7380),  # Z 50 / Z fc sensor
    'NIKON Z5_2': (13133, -5542, -1280, -4325, 12543, 1972, 34, 792, 7662),
}
SRGB_TO_XYZ = np.array([[.412453, .357580, .180423], [.212671, .715160, .072169], [.019334, .119193, .950227]])


def to_linear(rgb):
    if rgb.nbytes>large_image.MAP_BYTES and rgb.shape[0]>large_image.STRIP_ROWS:
        out=large_image.allocate(rgb.shape)
        for y,block in large_image.strips(rgb):out[y:y+len(block)]=to_linear(block)
        return out
    return np.where(rgb <= .04045, rgb / 12.92, np.maximum((rgb + .055) / 1.055, 0) ** 2.4).astype(np.float32)


def to_srgb(rgb):
    if rgb.nbytes>large_image.MAP_BYTES and rgb.shape[0]>large_image.STRIP_ROWS:
        out=large_image.allocate(rgb.shape)
        for y,block in large_image.strips(rgb):out[y:y+len(block)]=to_srgb(block)
        return out
    rgb = np.maximum(rgb, 0)
    return np.where(rgb <= .0031308, rgb * 12.92, 1.055 * rgb ** (1 / 2.4) - .055).astype(np.float32)


def resize_limit(image, limit):
    h, w = image.shape[:2]
    if limit and max(h, w) > limit:
        ratio = limit / max(h, w)
        return cv2.resize(image, (max(1, round(w * ratio)), max(1, round(h * ratio))), interpolation=cv2.INTER_AREA)
    return image


class Area(NamedTuple):
    """Block [y0:y1, x0:x1] of a frame that is width × height pixels (1.4.0)."""
    width: int
    height: int
    x0: int
    y0: int
    x1: int
    y1: int

    @property
    def shape(self):
        return self.y1 - self.y0, self.x1 - self.x0

    def grow(self, margin):
        return Area(self.width, self.height, max(0, self.x0 - margin), max(0, self.y0 - margin),
                    min(self.width, self.x1 + margin), min(self.height, self.y1 + margin))

    def inner(self, other):
        """Slices of ``other`` (contained in this area) relative to this area."""
        return (slice(other.y0 - self.y0, other.y1 - self.y0), slice(other.x0 - self.x0, other.x1 - self.x0))


def _linear_taps(dst, src, start, stop):
    # cv2.resize INTER_LINEAR: centre-aligned double coordinates, edge samples clamped.
    position = (np.arange(start, stop, dtype=np.float64) + .5) * (1. / (dst / src)) - .5
    index = np.floor(position).astype(np.int64)
    fraction = position - index
    fraction[index < 0] = 0
    index[index < 0] = 0
    high = index >= src - 1
    fraction[high] = 0
    index[high] = src - 1
    fraction = fraction.astype(np.float32)
    return index, np.minimum(index + 1, src - 1), np.float32(1) - fraction, fraction


def resize_region(image, size, area):
    """``cv2.resize(image, size, INTER_LINEAR)[area]`` for a 2-D image without the full output."""
    width, height = size
    h, w = image.shape[:2]
    xs, xs1, a0, a1 = _linear_taps(width, w, area.x0, area.x1)
    ys, ys1, b0, b1 = _linear_taps(height, h, area.y0, area.y1)
    rows = np.unique(np.concatenate([ys, ys1]))
    source = np.asarray(image, np.float32)[rows]
    horizontal = source[:, xs] * a0 + source[:, xs1] * a1
    return horizontal[np.searchsorted(rows, ys)] * b0[:, None] + horizontal[np.searchsorted(rows, ys1)] * b1[:, None]


def decode_mode(path, edits):
    """Only *initialized* edits may imply an old JPEG-based project.

    The 2.4.0 UI keeps the camera curve and the as-shot WB when the user
    selects linear. A pre-2.4 JPEG fallback has neither. For an ambiguous
    old recipe let the old decoder try first, so lossless RAW stays RAW.
    """
    if edits is None or Path(path).suffix.lower() not in ('.arw', '.nef'):
        return 'auto'
    if edits.get('decode_source') in ('embedded', 'sensor'):
        return edits['decode_source']
    profile = edits.get('develop', {})
    if (profile.get('mode') == 'linear' and profile.get('curve', develop.IDENTITY) == develop.IDENTITY
            and not edits.get('white_balance', {}).get('camera_kelvin')):
        return 'legacy'
    # Old, deliberately linear RAW edits retain a non-identity camera
    # curve. Do not silently substitute a JPEG if the decoder goes missing.
    if profile.get('curve', develop.IDENTITY) != develop.IDENTITY:
        return 'sensor'
    return 'auto'


def bind_source(info, *states):
    """The source belongs to the document, including its undo states."""
    if info.get('embedded'):
        mode = 'embedded'
    elif info.get('raw_decoder'):
        mode = 'sensor'
    else:
        return
    for state in states:
        state['decode_source'] = mode


def load_image(path, preview_limit=1600, develop_reference=False, clip=False, *, edits=None):
    """``_load_image`` with the photo's position from its XMP sidecar (2.1.2): a position chosen
    on the map wins over the camera's GPS."""
    rgb, info = _load_image(path, preview_limit, develop_reference, clip, mode=decode_mode(path, edits))
    return rgb, located(info, path)


def located(info, path):
    """``info`` with the position in the photo's XMP sidecar, if any (2.1.2).  The preview cache
    keeps what ``_load_image`` read and applies this every time, so a position chosen later shows."""
    from . import geo
    found = geo.sidecar_position(path)
    if found is not None:
        info['photo'] = photo_metadata.with_position(info.get('photo') or {}, found, 'xmp')
    return info


def _open_raw(path):
    """Open and unpack a sensor frame, or return None for the embedded fallback."""
    import rawpy
    try:
        raw = rawpy.imread(str(path))
    except rawpy.LibRawFileUnsupportedError:
        return None
    try:
        raw.unpack()
    except (rawpy.LibRawFileUnsupportedError, rawpy.LibRawDataError):
        raw.close()
        return None
    except BaseException:
        raw.close()
        raise
    return raw


def _load_image(path, preview_limit=1600, develop_reference=False, clip=False, *, mode='auto'):
    """RAW remains linear. Export decodes again at full resolution.

    The camera develop reference is derived for previews, or on request for a full decode
    (batch export of photos that were never opened, 1.4.1).

    Since 1.6.0 RAW colours are converted to linear sRGB in floating point without clipping:
    colours outside sRGB keep negative or above-one values for process version 2.  ``clip``
    limits them to 0–1 at once (a process-1 export, which would clip them anyway)."""
    path = Path(path)
    info = dict(name=path.name, format=path.suffix[1:].upper(), path=str(path.resolve()))
    if path.suffix.lower() == '.dng' and dng.is_rendered(path):
        width,height=dng.dimensions(path)
        rgb = dng.read(path,preview_limit)
        info.update(width=width,height=height,raw=False,note=tr('Lumen 16-bit 线性 DNG · 已应用编辑'))
        info['photo'] = photo_metadata.embedded(path)
        _copy_lens_info(info, path)
    elif path.suffix.lower() in RAW_EXTENSIONS:
        import rawpy
        from . import raw_snapshot
        snapshot = None

        def fallback(metadata=None, known=True):
            if mode == 'sensor':
                raise ValueError(tr('此工程需要 RAW 解码器，无法用内嵌 JPEG 替代。'))
            pixels, embedded = load_embedded(path, preview_limit, info, metadata, known)
            if mode in ('legacy', 'embedded') and preview_limit and raw_snapshot.header(path):
                embedded['can_upgrade_raw'] = True
                embedded['note'] = tr('为保留工程效果，继续使用内嵌 JPEG。可另存为 RAW 工程。')
            return pixels, embedded

        if mode == 'embedded':
            return fallback()
        if path.suffix.lower() == '.arw':
            # Keep the established rawpy path for every ARW it can already unpack.
            with ThreadPoolExecutor(1, thread_name_prefix='arw-tags') as reader:
                metadata = reader.submit(white_balance.metadata, path)
                opened = _open_raw(path)
                try:
                    tags, warning = metadata.result()
                except BaseException:
                    if opened is not None:
                        opened.close()
                    raise
            if opened is None and mode != 'legacy' and tags.get('Model') in (None, 'ILCE-7M5'):
                snapshot = opened = raw_snapshot.open_sensor(path, preview_limit)
        else:
            tags, warning = white_balance.metadata(path)
            if path.suffix.lower() == '.nef' and tags.get('NEFCompression') in NIKON_HIGH_EFFICIENCY:
                snapshot = opened = None if mode == 'legacy' else raw_snapshot.open_sensor(path, preview_limit)
                if opened is None:
                    return fallback((tags, warning))
            else:
                opened = _open_raw(path)
        if opened is None:
            return fallback((tags, warning), known=False)
        with opened as raw:
            # 2.3.2: before postprocess, which changes ``raw.sizes`` of a half-size decode.
            area, flip = picture_area(raw, path), raw.sizes.flip
            info['width'], info['height'] = raw_size(raw, path)
            info['raw'] = True
            info['camera_model'] = tags.get('Model', '')
            matrix = camera_matrix(raw, info['camera_model'])
            info['white_balance'] = white_balance.from_metadata(tags, white_balance.estimate(raw, matrix))
            # 2.3.3: a monochrome sensor (Pentax K-3 III Monochrome, Leica Monochrom) has one colour,
            # no white balance (its as-shot gains are 0 for that channel) and nothing to convert.
            mono = raw.num_colors == 1
            conversion = None if mono else matrix if matrix is not None else xyz_to_camera(raw)
            info['photo'] = photo_metadata.from_tags(tags)
            info['wb_warning'] = warning
            info['camera_wb_gains'] = list(raw.camera_whitebalance)
            _lens_info(info, tags)
            # 1.6.0: white-balanced camera RGB from LibRaw, converted here in float (LibRaw's own
            # conversion writes 16-bit integers and clips colours outside sRGB).
            # Bodies without any colour matrix keep LibRaw's own output, as before.
            balance = dict(user_wb=[1, 1, 1, 1]) if mono else dict(use_camera_wb=True)
            if snapshot is not None:
                rgb = snapshot.pixels
                info['raw_decoder'] = 'Sony ARW6' if path.suffix.lower() == '.arw' else (
                    'Nikon HE★' if tags.get('NEFCompression') == 14 else 'Nikon HE')
            else:
                rgb = raw.postprocess(no_auto_bright=True, output_bps=16, gamma=(1, 1),
                                      output_color=rawpy.ColorSpace.sRGB if conversion is None else rawpy.ColorSpace.raw,
                                      half_size=bool(preview_limit), user_flip=None,
                                      highlight_mode=rawpy.HighlightMode.Blend, **balance)
            if mono:
                # LibRaw returns one channel at full size (no half-size for a sensor without a mosaic).
                rgb = resize_limit(rgb[..., 0], preview_limit) if preview_limit else rgb[..., 0]
                rgb = np.repeat(rgb[..., None], 3, axis=2)
            # 2.3.2: the picture without LibRaw's tile padding (a view; astype copies only the picture).
            rgb = crop_picture(rgb, area, flip, 2 if preview_limit and not mono else 1).astype(np.float32)
            rgb /= 65535  # in place: a 61 MP frame would otherwise briefly need a second 700 MB copy
            if conversion is not None:
                camera_to_srgb(rgb, conversion, clip)
            if preview_limit or develop_reference:
                # 2.3.1: the camera picture's brightness (tone curve) and colourfulness (chroma).
                info['develop'] = develop.camera_reference(raw, resize_limit(rgb, 800), path)
        info['note'] = tr('LibRaw · 相机白平衡 · 线性 sRGB · 16-bit 解码')
        if snapshot is not None:
            info['note'] = info['raw_decoder'] + ' · ' + info['note'].replace('LibRaw', 'LibRaw 0.23')
    elif path.suffix.lower() in {'.tif', '.tiff', '.png'}:
        arr = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
        if arr is None:
            raise ValueError(tr('无法解码这张图片。'))
        # Pillow handles EXIF orientation and ICC for 8-bit sources; preserve 16-bit input.
        if arr.dtype == np.uint16:
            if arr.ndim == 2:
                arr = np.repeat(arr[..., None], 3, axis=2)
            from . import icc, icc_input
            profile = embedded_profile(path)
            own = icc.identify(profile)
            embedded = photo_metadata.embedded(path)
            tags = {} if embedded else white_balance.metadata(path)[0]
            pixels = arr[..., :3][..., ::-1]
            if own:
                # A LUMEN RAW export in Display P3 / Adobe RGB: back to linear sRGB primaries, unclipped.
                rgb = color.to_linear_srgb(pixels.astype(np.float32) / 65535, own)
                note = tr('{space} · 16-bit · 保留广色域', space=color.space(own).label)
            else:
                # 2.1.2: other matrix / TRC profiles and camera Adobe RGB are converted, unclipped.
                source, note = input_source(profile, tags, path)
                if source is not None:
                    rgb = icc_input.to_linear(np.ascontiguousarray(pixels), source)
                    note = tr('{space} · 16-bit · 保留广色域', space=note)
                else:
                    rgb = to_linear(pixels.astype(np.float32) / 65535)
                    note = tr('16-bit 输入按 sRGB 解读（这个文件的 ICC 配置文件无法读取）') if note else tr('sRGB · 16-bit')
            info.update(width=rgb.shape[1], height=rgb.shape[0], raw=False, note=note)
            info['photo'] = embedded or photo_metadata.from_tags(tags)
            if embedded:
                _copy_lens_info(info, path)
            else:
                _lens_info(info, tags)
        else:
            return load_pillow(path, preview_limit)
    else:
        return load_pillow(path, preview_limit)
    large_image.validate_size((info['height'],info['width']))
    return np.ascontiguousarray(resize_limit(rgb, preview_limit)), info


def _lens_info(info, tags):
    """EXIF facts and the lens profile match for lens corrections (1.5.1); never fails a load."""
    try:
        info['lens_exif'] = lens.exif_from_tags(tags)
        info['lens_match'] = lens.identify(info['lens_exif'])
    except Exception:
        log.exception('lens identification failed')
        info['lens_match'] = None


def _copy_lens_info(info, path):
    """``_lens_info`` of a picture LUMEN rendered itself (an AI copy, a DNG / TIFF export), 2.3.1:
    its lens facts travel in the file, with whether it is already corrected or cropped; copies of
    earlier versions take them from the original next to them.  Never fails a load."""
    try:
        info['lens_exif'], info['lens_match'] = lens.from_copy(
            photo_metadata.processing(path), info.get('photo'), path, (info['width'], info['height']))
    except Exception:
        log.exception('lens identification of a rendered copy failed')
        info['lens_exif'] = info['lens_match'] = None


#: Sony RAW extensions (2.3.2: tile padding, see ``picture_area``).
SONY_RAW = {'.arw', '.sr2', '.srf'}
#: Sony's lossless compressed RAW stores the sensor in tiles of this many pixels.
SONY_TILE = 512


def picture_area(raw, path):
    """``(x0, y0, width, height)`` of the picture inside LibRaw's visible frame, in sensor
    orientation, when LibRaw shows more than the camera's picture; None otherwise (2.3.2).

    Sony's lossless compressed RAW (ILCE-7M5 / A7 V, ILCE-1M2 / A1 II, DSC-RX1RM3…) stores the
    sensor in 512-pixel tiles.  For bodies the bundled LibRaw 0.22 has no size entry for, it shows
    the whole tile grid — 7168 × 5120 for the A7 V's 7008 × 4672 picture, with empty black bands at
    the right and bottom and the wrong aspect ratio.  The file's DefaultCrop is the camera's
    picture (as Lightroom shows it).  Bodies LibRaw knows keep its own frame: their default crop
    only trims a few edge pixels, and photos edited earlier keep their size."""
    # New sensor decodes use the same active area as the camera JPEG previously shown.
    if getattr(raw, 'camera_crop', None) is not None:
        return raw.camera_crop
    if Path(path).suffix.lower() not in SONY_RAW:
        return None
    s = raw.sizes
    if s.left_margin or s.top_margin or s.width % SONY_TILE or s.height % SONY_TILE:
        return None
    x0, y0, width, height = s.crop_left_margin, s.crop_top_margin, s.crop_width, s.crop_height
    if width <= 0 or height <= 0 or x0 < 0 or y0 < 0 or x0 + width > s.width or y0 + height > s.height:
        return None
    if s.width - width <= .01 * s.width and s.height - height <= .01 * s.height:
        return None
    return x0, y0, width, height


def raw_size(raw, path):
    """``(width, height)`` of a RAW photo as displayed (orientation applied), 2.3.2."""
    s = raw.sizes
    area = picture_area(raw, path)
    width, height = (area[2], area[3]) if area else (s.width, s.height)
    return (height, width) if s.flip in (5, 6) else (width, height)


def crop_picture(image, area, flip, scale=1):
    """View of ``picture_area`` in a decode LibRaw already oriented by ``flip`` (0, 3, 5, 6);
    ``scale`` 2 for a half-size decode.  ``image`` itself when ``area`` is None (2.3.2)."""
    if area is None:
        return image
    x0, y0, width, height = (v // scale for v in area)
    x1, y1 = x0 + width, y0 + height
    rows, cols = image.shape[:2]
    w, h = (rows, cols) if flip in (5, 6) else (cols, rows)        # sensor-oriented size
    if flip == 3:
        return image[h - y1:h - y0, w - x1:w - x0]
    if flip == 5:        # 90° counter-clockwise: sensor x runs bottom to top
        return image[w - x1:w - x0, y0:y1]
    if flip == 6:        # 90° clockwise: sensor y runs right to left
        return image[x0:x1, h - y1:h - y0]
    return image[y0:y1, x0:x1]


def camera_matrix(raw, model):
    """Lumen's XYZ → camera matrix when LibRaw has none for this body, otherwise None (1.5.2)."""
    if np.any(raw.rgb_xyz_matrix[:3]):
        return None
    values = CAMERA_MATRICES.get(model.strip())
    if values is None:
        log.warning('no colour matrix for %r: colours stay in camera RGB', model)
        return None
    return np.asarray(values, np.float64).reshape(3, 3) / 10000


def xyz_to_camera(raw):
    """LibRaw's XYZ → camera matrix of this body, or None when it has none (1.6.0)."""
    matrix = np.asarray(raw.rgb_xyz_matrix[:3], np.float64)
    return matrix if np.any(matrix) and np.all(np.abs((matrix @ SRGB_TO_XYZ).sum(axis=1)) > 1e-9) else None


def camera_to_srgb(rgb, cam_xyz, clip=True):
    """In place: white-balanced camera RGB → linear sRGB, as LibRaw converts with its own matrix
    (cam_xyz_coeff: rows normalised so white stays white).  ``clip`` limits the result to 0–1
    like LibRaw's 16-bit output; without it colours outside sRGB are kept (1.6.0)."""
    srgb_to_camera = cam_xyz @ SRGB_TO_XYZ
    srgb_to_camera /= srgb_to_camera.sum(axis=1, keepdims=True)
    matrix = np.linalg.inv(srgb_to_camera).astype(np.float32)
    for y in range(0, rgb.shape[0], 512):
        block = rgb[y:y + 512]
        block[...] = cv2.transform(block, matrix)
        if clip:
            np.clip(block, 0, 1, out=block)
    return rgb


def clip01(x):
    """``x`` limited to 0–1 (process 1 starts from a clipped decode); ``x`` itself when it is."""
    if x.nbytes > large_image.MAP_BYTES and x.shape[0] > large_image.STRIP_ROWS:
        if all(block.min() >= 0 and block.max() <= 1 for _, block in large_image.strips(x)):
            return x
        out = large_image.allocate(x.shape)
        for y, block in large_image.strips(x):
            np.clip(block, 0, 1, out=out[y:y + len(block)])
        return out
    if x.size and x.min() >= 0 and x.max() <= 1:
        return x
    return np.clip(x, 0, 1).astype(np.float32, copy=False)


def process_version(edits):
    return 2 if edits.get('process', 1) == 2 else 1


def develop_view(source, edits):
    """Developed starting point of ``source`` (no slider edits) as display sRGB 0–1:
    the before / after comparison, luminance-mask reference, AI selections, thumbnails."""
    settings = edits.get('develop', {})
    if process_version(edits) == 2:
        return tone.develop_view(source, settings)
    return np.clip(to_srgb(develop.apply(clip01(source), settings)), 0, 1)


def selection_view(source, edits):
    """``develop_view`` of the lens-corrected, retouched frame: what AI selections and luminance
    masks look at.  2.1.0: retouching is included, so an object removed with AI is neither found
    again nor kept in a mask as a ghost."""
    return develop_view(retouch.apply(lens.correct(source, edits), edits.get('retouch', [])), edits)


def load_embedded(path, limit, info, metadata=None, known=True):
    """Sensor data LibRaw cannot decode (e.g. Nikon "High Efficiency" NEF): open the camera's
    full-size embedded JPEG instead, as an 8-bit sRGB photograph (1.4.1).

    ``known`` is False when the compression was not recognised from the metadata (1.5.2)."""
    import rawpy
    from . import previews
    # A handle whose unpack failed no longer returns previews; open the file again.
    try:
        opened = rawpy.imread(str(path))
    except rawpy.LibRawFileUnsupportedError:
        opened = None
    if opened is None:
        # 2.3.2: LibRaw cannot open the file at all (Sony "Compressed RAW 2"): ExifTool reads the JPEG.
        found = previews.exiftool_jpeg(path)
        preview = width = height = None
        if found is not None:
            data, flip, size = found
            try:
                preview = previews.jpeg_view(data, None, flip)
            except Exception:
                log.info('embedded JPEG of %s unreadable', path, exc_info=True)
            if preview is not None:
                width, height = size or (preview.shape[1], preview.shape[0])
    else:
        with opened as raw:
            preview = previews.libraw_preview(raw)
            width, height = raw_size(raw, path)
    if preview is None or preview.shape[0] * preview.shape[1] < .5 * width * height:
        size = f'{preview.shape[1]} × {preview.shape[0]}' if preview is not None else tr('无')
        raise ValueError(tr('内置 LibRaw 无法解码这个文件的传感器数据（例如尼康“高效率”压缩），文件内嵌的预览（{size}）也不足以编辑。请在相机中改用无损压缩 RAW，或先用厂商软件转换为 DNG / TIFF。', size=size))
    from . import icc_input
    tags, warning = metadata or white_balance.metadata(path)
    # 2.1.2: the camera writes this JPEG in the colour space set in the camera (sRGB or Adobe RGB).
    space = icc_input.camera_space(tags, path.name)
    label = color.space(space).label
    info.update(width=preview.shape[1], height=preview.shape[0], raw=False, embedded=True,
                format=info['format'] + tr(' · 内嵌 JPEG'),
                camera_model=tags.get('Model', ''), wb_warning=warning, input_space=space or 'srgb',
                note=tr('内置 LibRaw 不支持这种 RAW 压缩（如尼康“高效率”），已改用相机内嵌的全尺寸 JPEG：8 位 {space}，相机白平衡与风格已应用', space=label) if known else
                tr('内置 LibRaw 无法解码这个文件的传感器数据（压缩格式不受支持或数据不完整），已改用相机内嵌的全尺寸 JPEG：8 位 {space}，相机白平衡与风格已应用', space=label))
    info['photo'] = photo_metadata.from_tags(tags)
    _lens_info(info, tags)
    large_image.validate_size(preview.shape)
    image = Image.fromarray(np.ascontiguousarray(preview))
    if limit:
        image.thumbnail((limit, limit), Image.Resampling.LANCZOS)
    if space:
        return icc_input.to_linear(np.asarray(image), icc_input.standard(space)), info
    rgb = np.asarray(image).astype(np.float32)
    rgb /= 255
    return to_linear(rgb), info


def embedded_profile(path):
    """ICC profile bytes embedded in a TIFF or PNG / JPEG, or None."""
    try:
        if Path(path).suffix.lower() in ('.tif', '.tiff'):
            import tifffile
            with tifffile.TiffFile(path) as f:
                tag = f.pages[0].tags.get(34675)
                return bytes(tag.value) if tag else None
        with Image.open(path) as src:
            return src.info.get('icc_profile')
    except (OSError, ValueError):
        return None


def input_source(profile, tags, path):
    """2.1.2: ``(icc_input.Source, label)`` for a photo that is not plain sRGB: an embedded matrix /
    TRC profile, or no profile and the camera's Adobe RGB.  ``(None, label)`` for a profile that
    cannot be read here (lookup tables: LittleCMS converts it), ``(None, '')`` for sRGB."""
    from . import icc_input
    if profile:
        source = icc_input.read(profile)
        if source is None:
            return None, 'ICC'
        return (None, '') if icc_input.is_identity(source) else (source, source.label)
    space = icc_input.camera_space(tags, Path(path).name)
    if space:
        source = icc_input.standard(space)
        return source, tr('{space}（相机色彩空间）', space=source.label)
    return None, ''


def load_pillow(path, limit):
    from . import icc, icc_input
    with Image.open(path) as src:
        large_image.validate_size((src.height,src.width))
        img = ImageOps.exif_transpose(src)
        profile = src.info.get('icc_profile')
        own = icc.identify(profile)
        tags = white_balance.metadata(path)[0]
        source, label = (None, '') if own else input_source(profile, tags, path)
        if own:
            img = img.convert('RGB')        # a LUMEN RAW export in Display P3 / Adobe RGB: decoded below
            note = tr('{space} · EXIF 方向已应用', space=color.space(own).label)
        elif source is not None:
            img = img.convert('L' if source.gray else 'RGB')    # decoded below, wide gamut kept
            note = tr('{space} · ICC 色彩管理 · EXIF 方向已应用', space=label)
        elif profile:
            import io
            img = ImageCms.profileToProfile(img.convert('CMYK' if img.mode == 'CMYK' else 'RGB'),
                                           ImageCms.ImageCmsProfile(io.BytesIO(profile)),
                                           ImageCms.createProfile('sRGB'), outputMode='RGB')
            note = tr('ICC → sRGB · EXIF 方向已应用') if label else tr('sRGB · EXIF 方向已应用')
        else:
            img = img.convert('RGB')
            note = tr('sRGB · EXIF 方向已应用')
        info = dict(name=path.name, width=img.width, height=img.height, raw=False,
                    format=path.suffix[1:].upper(), path=str(path.resolve()), note=note)
        info['photo'] = photo_metadata.from_tags(tags)
        _lens_info(info, tags)
        if limit:
            img.thumbnail((limit, limit), Image.Resampling.LANCZOS)
        if own:
            return color.to_linear_srgb(np.asarray(img).astype(np.float32) / 255, own), info
        if source is not None:
            return icc_input.to_linear(np.asarray(img), source), info
        return to_linear(np.asarray(img).astype(np.float32) / 255), info


SPATIAL_KEYS = ('denoise', 'color_noise', 'dehaze', 'clarity', 'texture', 'sharpness')
TONAL_KEYS = ('exposure', 'temperature', 'tint', 'contrast', 'shadows', 'highlights', 'blacks', 'whites')
GPU_TILE = 1024
#: Pixels per GPU graph run: a 1600-pixel preview runs as one tile (fewer kernel launches).
GPU_TILE_PIXELS = 2 ** 21


#: 1.8.0: the CPU's pointwise stages run on row strips in parallel.  NumPy releases the GIL in its
#: array loops, so the strips scale with the cores (a 1.7 MP preview: about 4x on 8 threads).
STRIP_PIXELS = 1 << 17
#: 2.3.0: most pixels a strip holds.  A stage needs several times its block in temporaries (the
#: process-2 tone stage about 100 bytes per pixel); with one strip per thread a 61 MP export held
#: all of them at once (7 GB).  More strips than threads keep that to a few at a time.
STRIP_WORK = 1 << 21
_STRIP_THREAD = 'lumen-strip'
_strip_pool = None
_strip_lock = threading.Lock()


_interactive = threading.local()


@contextmanager
def interactive_strips():
    # Only a disposable slider preview may use smaller work units. Parallel exports,
    # full renders and tile workers keep the existing boundaries and rounding.
    previous = getattr(_interactive, 'active', False)
    _interactive.active = True
    try:
        yield
    finally:
        _interactive.active = previous


def in_strips(image, stage):
    """``stage(block, y0, y1)`` over row strips of ``image`` on the CPU threads, stacked again;
    for a pointwise stage the same values as ``stage(image, 0, height)``."""
    global _strip_pool
    h, w = image.shape[:2]
    minimum = 32768 if getattr(_interactive, 'active', False) else STRIP_PIXELS
    count = min(performance.THREADS, h, h * w // minimum)
    if count < 2 or threading.current_thread().name.startswith(_STRIP_THREAD):
        return stage(image, 0, h)
    with _strip_lock:
        if _strip_pool is None:
            _strip_pool = ThreadPoolExecutor(performance.THREADS, thread_name_prefix=_STRIP_THREAD)
    count = max(count, min(h, -(-h * w // STRIP_WORK)))
    bounds = [h * i // count for i in range(count + 1)]
    parts = _strip_pool.map(lambda i: stage(image[bounds[i]:bounds[i + 1]], bounds[i], bounds[i + 1]), range(count))
    out = None
    for i, part in enumerate(parts):
        if out is None:
            out = np.empty((h,) + part.shape[1:], part.dtype)
        out[bounds[i]:bounds[i + 1]] = part
    return out


def strip_spec(spec, shape, y0, y1):
    """The process-2 tone ``spec`` of a block of ``shape`` for its rows y0:y1, so the local tone
    context is sampled where those rows lie in the frame."""
    if spec is None or spec.context is None:
        return spec
    h, w = shape[:2]
    area = spec.area or Area(w, h, 0, 0, w, h)
    return spec._replace(area=Area(area.width, area.height, area.x0, area.y0 + y0, area.x1, area.y0 + y1))


def has_spatial(a):
    return any(a.get(k, 0) for k in SPATIAL_KEYS)


class Backend:
    """Pixel backend. DirectML / CUDA run the pointwise ONNX graphs, Metal the same stages
    as compute kernels on macOS (1.3.1); NumPy is the reference.

    CuPy is an experimental, opt-in path since 1.3.0 (``LUMEN_EXPERIMENTAL_CUPY=1``);
    ``LUMEN_COMPUTE=cpu`` forces the CPU for troubleshooting.
    """

    def __init__(self, mode='auto'):
        self.xp = np
        self.use_dml = False
        self.metal = None
        self.cuda = None
        self._sessions = {}
        self.name = 'CPU · NumPy / OpenCV'
        self.warning = ''
        if mode == 'cpu' or compute.requested_mode() == 'cpu':
            if mode != 'cpu':
                self.warning = tr('LUMEN_COMPUTE=cpu：已按设置使用 CPU。')
            return
        if sys.platform == 'darwin':
            self._init_metal()
            return
        if compute.cupy_enabled():
            try:
                import cupy as cp
                if cp.cuda.runtime.getDeviceCount():
                    test = cp.array([1.], dtype=cp.float32)
                    float(cp.asnumpy(test)[0])
                    self.xp = cp
                    name = cp.cuda.runtime.getDeviceProperties(0)['name']
                    self.name = 'CUDA · ' + (name.decode() if isinstance(name, bytes) else str(name)) + tr('（实验）')
            except Exception:
                log.info('CuPy unavailable', exc_info=True)
        if self.xp is np and sys.platform.startswith('linux'):
            self._init_cuda()
        if self.xp is np and self.cuda is None:
            try:
                ort = performance.onnxruntime()
                available = ort.get_available_providers()
                adapter = compute.preferred_adapter()
                mode = compute.requested_mode()
                if mode in ('auto', 'dml') and adapter and 'DmlExecutionProvider' in available:
                    self.use_dml = True
                    self.name = 'DirectML · ' + adapter[1]
                elif mode in ('auto', 'cuda') and 'CUDAExecutionProvider' in available and \
                        compute.cuda_runtime_ready() and (adapter is not None or mode == 'cuda'):
                    # Without CuPy (or when its kernels failed) the pointwise ONNX graphs run
                    # through the CUDA execution provider.  Windows keeps DirectML above;
                    # macOS uses its Metal kernels.
                    self.use_dml = True
                    self.name = 'CUDA · ' + (adapter[1] if adapter else 'ONNX Runtime')
            except Exception:
                log.info('GPU pixel graph detection failed', exc_info=True)
        if self.xp is np and self.cuda is None and not self.use_dml:
            self.warning = tr('没有可用的 {gpu_label}，已使用 CPU。', gpu_label=self.gpu_label)

    def _init_cuda(self):
        """Compile the native CUDA kernels; failure leaves the ONNX / CPU paths in place."""
        if compute.requested_mode() not in ('auto', 'cuda'):
            return
        from . import cuda
        self.cuda = cuda.pipeline()
        if self.cuda is None:
            log.info('CUDA pixel kernels unavailable: %s', cuda.last_error())
        else:
            self.name = 'CUDA · ' + self.cuda.name

    def _init_metal(self):
        from . import metal
        if compute.requested_mode() not in ('auto', 'metal'):
            self.warning = tr('LUMEN_COMPUTE={v} 不适用于 macOS，已使用 CPU。', v=compute.requested_mode())
            return
        self.metal = metal.pipeline()
        if self.metal is None:
            self.warning = tr('Metal 不可用，已使用 CPU：') + metal.last_error()
        else:
            self.name = 'Metal · ' + self.metal.name

    @property
    def gpu_label(self):
        if self.metal is not None or sys.platform == 'darwin':
            return 'Metal'
        return 'CUDA' if self.cuda is not None or sys.platform.startswith('linux') else 'DirectML'

    @property
    def gpu_pointwise(self):
        """True while the fused stages run on the GPU (DirectML graphs, Metal or CUDA kernels)."""
        return self.use_dml or self.metal is not None or self.cuda is not None

    @property
    def gpu_version2(self):
        """True when the process-2 stages run on the GPU (each pipeline tests it separately)."""
        return (self.use_dml or (self.metal is not None and self.metal.version2)
                or (self.cuda is not None and self.cuda.version2))

    def _disable_gpu(self, warning):
        self.name = tr('CPU · {gpu_label} 回退', gpu_label=self.gpu_label)
        self.use_dml = False
        self.metal = None
        self.cuda = None
        self.warning = warning
        log.warning('GPU pixel graphs disabled: %s', warning)
        compute.state.report('CPUExecutionProvider', warning=warning)

    def _session(self, kind):
        if kind not in self._sessions:
            self._sessions[kind] = compute.session(gpu_graphs.model(kind), True)
        return self._sessions[kind]

    def _run_graph(self, kind, image, inputs):
        """Channel-last 1024² tiles: pointwise graphs have no boundary effects.  Inputs the
        size of the image (process 2's local tone coefficients) are tiled with it."""
        if self.cuda is not None:
            out = self.cuda.run(kind, image, inputs)
            compute.state.report('CUDAExecutionProvider', self.cuda.name,
                                 tr('CUDA · {name} · 逐像素显影', name=self.cuda.name))
            return out
        if self.metal is not None:
            from .metal import PROVIDER
            out = self.metal.run(kind, image, inputs)
            compute.state.report(PROVIDER, self.metal.name, tr('Metal · {name} · 逐像素显影', name=self.metal.name))
            return out
        session = self._session(kind)
        height, width = image.shape[:2]
        tiled = {k for k, v in inputs.items() if v.ndim == 4 and v.shape[1:3] == (height, width)}
        out = large_image.allocate(image.shape)
        columns = min(width, 2 * GPU_TILE)
        rows = max(1, min(height, GPU_TILE_PIXELS // columns))
        for y in range(0, height, rows):
            for x in range(0, width, columns):
                tile = np.ascontiguousarray(image[y:y + rows, x:x + columns], dtype=np.float32)[None]
                feed = dict(inputs, image=tile)
                for k in tiled:
                    feed[k] = np.ascontiguousarray(inputs[k][:, y:y + rows, x:x + columns])
                out[y:y + tile.shape[1], x:x + tile.shape[2]] = session.run(None, feed)[0][0]
        if session.get_providers()[0] == 'CPUExecutionProvider' and self.use_dml:
            self._disable_gpu(compute.state.snapshot()[3] or tr('{gpu_label} 已回退 CPU。', gpu_label=self.gpu_label))
        return out

    def _gpu(self, kind, image, inputs):
        try:
            result = self._run_graph(kind, image, inputs)
            # A driver can return invalid floats without failing the call. Never
            # let them become black pixels during the integer conversion.
            for row in range(0, len(result), 512):
                if not np.isfinite(result[row:row + 512]).all():
                    raise FloatingPointError(f'{kind}: non-finite GPU output')
            return result
        except Exception as exc:
            log.exception('GPU graph %s failed', kind)
            self._disable_gpu(tr('{gpu_label} 运行失败，自动回退 CPU：', gpu_label=self.gpu_label) + str(exc)[:120])
            return None

    def tonal(self, image, a, spec=None):
        """Process 1 tone stage, or process 2 (``tone``) when ``spec`` is given."""
        if spec is not None:
            return self._tonal2(image, a, spec)
        if self.gpu_pointwise:
            result = self._gpu('tonal', image, gpu_graphs.tonal_inputs(a))
            if result is not None:
                return result
        try:
            xp = self.xp
            result = self._tonal(image, a, xp) if xp is not np else \
                in_strips(image, lambda block, *_: self._tonal(block, a, np))
            if xp is not np:
                result = self.xp.asnumpy(result)
                compute.state.report('CUDAExecutionProvider',self.name,tr('CuPy · CUDA 光影显影（实验）'))
            else:
                compute.state.report('CPUExecutionProvider',detail=tr('{threads} 线程 · NumPy 光影显影', threads=performance.THREADS))
            return result
        except Exception as exc:
            if self.xp is np:
                raise
            log.exception('CuPy tonal failed')
            self.xp = np
            self.name = tr('CPU · CUDA 回退')
            self.warning = tr('CUDA 运行失败，自动回退 CPU：') + str(exc)[:100]
            compute.state.report('CPUExecutionProvider',warning=self.warning)
            return self._tonal(image, a, np)

    def _tonal2(self, image, a, spec):
        if self.gpu_version2 and not color.wide(spec.space):
            inputs = gpu_graphs.tonal2_inputs(a, spec, image.shape)
            result = self._gpu('tonal2', image, inputs)
            if result is not None and self._shadows_ok(image, result, None, spec, a, inputs):
                return result
        compute.state.report('CPUExecutionProvider', detail=tr('{threads} 线程 · NumPy 光影显影', threads=performance.THREADS))
        return in_strips(image, lambda block, y0, y1: tone.tonal(block, a, strip_spec(spec, image.shape, y0, y1)))

    def color(self, image, edits, space=None):
        """Saturation / vibrance, HSL, curves, monochrome and grading (``space``: output colour
        space of process 2; the GPU graphs map into sRGB, other spaces use NumPy)."""
        if color.wide(space):
            return cpu_color_stage(image, edits, space)
        if process_version(edits) == 2:
            if self.gpu_version2:
                kind = 'color2lab' if gpu_graphs.lab_stage(edits) else 'color2'
                result = self._gpu(kind, image, gpu_graphs.color2_inputs(edits))
                if result is not None and self._shadows_ok(image, result, edits):
                    return result
        elif self.gpu_pointwise:
            result = self._gpu('color', image, gpu_graphs.color_inputs(edits))
            if result is not None:
                return result
        return cpu_color_stage(image, edits)

    def _shadows_ok(self, image, result, edits=None, spec=None, adjustments=None, inputs=None):
        """Check black and almost-black output against the same stage on CPU (#23).

        Local exposure coefficients are sampled at the original positions, not
        resized to the list of pixels. This also covers the two separate passes
        used with sharpening/denoising. Never lift intended blacks.
        """
        for start in range(0, len(result), 512):
            block = result[start:start + 512:4, ::4]
            dark = (block[..., 0] <= 4/255) & (block[..., 1] <= 4/255) & (block[..., 2] <= 4/255)
            if not dark.any():
                continue
            # Bound the CPU comparison even for a night sky. Include the most
            # luminous input among the candidates so large black borders cannot
            # hide a smaller patch of lost detail.
            source = image[start:start + 512:4, ::4]
            light = color.luminance(source)
            indices = np.flatnonzero(dark & (light > 0))
            if not indices.size:
                continue
            if indices.size > 512:
                brightest = indices[light.ravel()[indices].argmax()]
                indices = np.append(indices[::(indices.size + 510) // 511], brightest)
            rows, cols = np.unravel_index(indices, dark.shape)
            reference = source[rows, cols][None]
            if spec is not None:
                local = None
                if spec.context is not None and tone.needs_context(adjustments):
                    local = inputs['local_ab'][:, start + 4 * rows, 4 * cols, :]
                reference = tone.tonal(reference, adjustments, spec, coefficients=local)
            if edits is not None:
                reference = color_stage(reference, edits)
            if np.any(reference[0] - block[rows, cols] > 2 / 255):
                self._disable_gpu(tr('{gpu_label} 运行失败，自动回退 CPU：', gpu_label=self.gpu_label)
                                  + 'GPU/CPU shadow mismatch')
                return False
        return True

    def fused(self, image, edits, spec=None):
        """Tonal + color in one GPU pass; only valid without spatial detail tools."""
        a = edits['adjustments']
        if spec is not None:
            if self.gpu_version2:
                inputs = dict(gpu_graphs.tonal2_inputs(a, spec, image.shape), **gpu_graphs.color2_inputs(edits))
                result = self._gpu('fused2lab' if gpu_graphs.lab_stage(edits) else 'fused2', image, inputs)
                if result is not None and self._shadows_ok(image, result, edits, spec, a, inputs):
                    return result
            return cpu_color_stage(self.tonal(image, a, spec), edits)
        if self.gpu_pointwise:
            inputs = dict(gpu_graphs.tonal_inputs(a), **gpu_graphs.color_inputs(edits))
            result = self._gpu('fused', image, inputs)
            if result is not None:
                return result
        return cpu_color_stage(self.tonal(image, a), edits)

    def _tonal_dml(self, image, a):
        return self._run_graph('tonal', image, gpu_graphs.tonal_inputs(a))

    @staticmethod
    def _tonal(image, a, xp):
        x = xp.asarray(image, dtype=xp.float32).copy()
        temp, tint = a['temperature'] / 100, a['tint'] / 100
        gains = xp.asarray([2 ** (.4 * temp + .15 * tint), 2 ** (-.15 * tint),
                            2 ** (-.4 * temp + .15 * tint)], dtype=xp.float32)
        x *= 2 ** a['exposure'] * gains
        lum = x[..., 0] * .2126 + x[..., 1] * .7152 + x[..., 2] * .0722
        p = xp.clip(lum, 0, 1) ** .45
        sw = (1 - p) ** 2
        hw = p ** 3
        stops = (a['shadows'] * sw + a['highlights'] * hw) / 65
        stops += (a['blacks'] * (1 - p) ** 6 + a['whites'] * p ** 6) / 85
        x *= (2 ** stops)[..., None]
        x = xp.maximum(x, 0)
        x = xp.where(x <= .0031308, x * 12.92, 1.055 * x ** (1 / 2.4) - .055)
        if a['contrast']:
            x = (x - .5) * (1 + a['contrast'] / 125) + .5
        return xp.clip(x, 0, 1)


def dehaze_context(rgb, amount):
    """Atmospheric light and low-resolution transmission of a whole frame (dark channel prior)."""
    small = resize_limit(rgb, 900)
    dark = cv2.erode(np.min(small, axis=2), np.ones((15, 15), np.uint8))
    ids = np.argpartition(dark.ravel(), max(0, dark.size - max(1, dark.size // 500)))[-max(1, dark.size // 500):]
    air = np.maximum(np.max(small.reshape(-1, 3)[ids], axis=0), .35)
    norm = np.min(small / air, axis=2)
    transmission = 1 - min(.9, amount / 110) * cv2.erode(norm, np.ones((15, 15), np.uint8))
    return air, cv2.GaussianBlur(transmission, (0, 0), 7)


def dehaze(rgb, amount, context=None, area=None):
    # Whole-frame statistics; a block (``area``) needs the ``context`` of its frame.
    air, transmission = context if context is not None else dehaze_context(rgb, amount)
    if area is None:
        transmission = cv2.resize(transmission, (rgb.shape[1], rgb.shape[0]))
    else:
        transmission = resize_region(transmission, (area.width, area.height), area)
    return np.clip((rgb - air) / np.maximum(transmission[..., None], .22) + air, 0, 1)


def reduce_noise(x, a):
    """Luminance and color noise reduction (Lab bilateral filters)."""
    if a.get('denoise', 0) > 0 or a.get('color_noise', 0) > 0:
        lab = cv2.cvtColor(x, cv2.COLOR_RGB2Lab)
        if a.get('denoise', 0) > 0:
            smooth = cv2.bilateralFilter(lab[..., 0], 7, max(1., a.get('denoise', 0) / 4), 3)
            mix = a.get('denoise', 0) / 100
            lab[..., 0] = lab[..., 0] * (1 - mix) + smooth * mix
        if a.get('color_noise', 0) > 0:
            mix = a.get('color_noise', 0) / 100
            for c in (1, 2):
                smooth = cv2.bilateralFilter(lab[..., c], 9, max(1., a.get('color_noise', 0) / 3), 4)
                lab[..., c] = lab[..., c] * (1 - mix) + smooth * mix
        x = np.clip(cv2.cvtColor(lab, cv2.COLOR_Lab2RGB), 0, 1)
    return x


def spatial_details(rgb, a, detail_scale=1., reference_shape=None, dehaze_context=None, area=None):
    """Neighbourhood tools. ``reference_shape`` keeps radii of a padded region equal to the full frame;
    a block of a frame (``area``) takes its dehaze statistics from ``dehaze_context``.

    2.3.0: the tools work in place on one copy of the frame (``rgb`` itself is never changed),
    in the same order of operations as before, so results are identical with a third of the
    frame-sized temporaries."""
    x = np.ascontiguousarray(rgb, dtype=np.float32)
    own = x is not rgb
    short = min((reference_shape or x.shape)[:2])

    def writable():
        nonlocal x, own
        if not own:
            x, own = x.copy(), True
        return x
    if a.get('denoise', 0) > 0 or a.get('color_noise', 0) > 0:
        x, own = reduce_noise(x, a), True
    if a.get('dehaze', 0) > 0:
        x, own = dehaze(x, a.get('dehaze', 0), dehaze_context, area), True
    elif a.get('dehaze', 0) < 0:
        writable()
        x *= 1 + a.get('dehaze', 0) / 220
        x -= a.get('dehaze', 0) / 220
    if a.get('clarity', 0):
        lum = cv2.cvtColor(x, cv2.COLOR_RGB2GRAY)
        lum -= cv2.GaussianBlur(lum, (0, 0), max(1., short / 90))
        lum *= a.get('clarity', 0)
        lum /= 65
        writable()
        x += lum[..., None]
        np.clip(x, 0, 1, out=x)
        del lum
    if a.get('texture', 0):
        # Band-pass detail: keep large structures and the finest sensor noise out.
        lum = cv2.cvtColor(x, cv2.COLOR_RGB2GRAY)
        radius = max(.65, short / 800)
        band = cv2.GaussianBlur(lum, (0, 0), radius)
        band -= cv2.GaussianBlur(lum, (0, 0), radius * 3.5)
        del lum
        np.clip(band, -.08, .08, out=band)
        band *= a['texture']
        band /= 65
        writable()
        x += band[..., None]
        np.clip(x, 0, 1, out=x)
        del band
    if a.get('sharpness', 0) > 0:
        delta = cv2.GaussianBlur(x, (0, 0), max(.45, detail_scale))
        np.subtract(x, delta, out=delta)
        weight = np.abs(delta)
        weight /= .008
        np.minimum(1, weight, out=weight)
        delta *= weight
        del weight
        delta *= a.get('sharpness', 0)
        delta /= 40
        writable()
        x += delta
        np.clip(x, 0, 1, out=x)
    return x


def spatial_margin(a, shape, detail_scale=1.):
    """Pixels of context a padded region needs so spatial_details matches the full frame."""
    short = min(shape[:2])
    margin = 0.
    if a.get('denoise', 0) > 0 or a.get('color_noise', 0) > 0:
        margin += 5
    if a.get('clarity', 0):
        margin += 4 * max(1., short / 90)
    if a.get('texture', 0):
        margin += 4 * 3.5 * max(.65, short / 800)
    if a.get('sharpness', 0) > 0:
        margin += 4 * max(.45, detail_scale)
    return int(np.ceil(margin)) + 4 if margin else 0


def saturation(x, a):
    lum = x[..., 0:1] * .2126 + x[..., 1:2] * .7152 + x[..., 2:3] * .0722
    amount = 1 + a.get('saturation', 0) / 100
    if a.get('vibrance', 0):
        spread = (color._channel_max(x) - color._channel_min(x))[..., None]
        amount = amount + a.get('vibrance', 0) / 100 * (1 - spread)
    return np.clip(lum + (x - lum) * amount, 0, 1)


def details(rgb, a, detail_scale=1., reference_shape=None, version=1, space=None):
    x = spatial_details(rgb, a, detail_scale, reference_shape)
    # 2.3.0: per pixel, so in bounded strips (``in_strips``) like the other colour stages.
    if version == 2:
        return in_strips(x, lambda block, *_: color.adjust(block, a.get('saturation', 0), a.get('vibrance', 0), value=space))
    return in_strips(x, lambda block, *_: saturation(block, a))


def monochrome(x):
    lum = x[..., 0] * .2126 + x[..., 1] * .7152 + x[..., 2] * .0722
    return np.repeat(lum[..., None], 3, axis=2)


def color_stage(x, edits, space=None):
    """CPU reference for the pointwise color graph (after spatial details); process 2 maps into
    the output colour space ``space`` (sRGB by default)."""
    if process_version(edits) == 2:
        # Process 2: curves, then one OkLCh pass (saturation, mixer, monochrome, grading).
        a = edits['adjustments']
        x = apply_curves(x, edits['curves'], edits.get('curve_mode', 'linear'), edits.get('tone_curve'))
        # 2.3.1: the camera colour reference of the develop starting point rides on saturation.
        x = color.adjust(x, tone.look_saturation(edits), a['vibrance'], edits['hsl'], edits.get('monochrome', False),
                         edits.get('grading', {}), space)
        return np.clip(x, 0, 1).astype(np.float32)
    x = saturation(x, edits['adjustments'])
    x = apply_hsl(x, edits['hsl'])
    x = apply_curves(x, edits['curves'], edits.get('curve_mode', 'linear'), edits.get('tone_curve'))
    if edits.get('monochrome', False):
        x = monochrome(x)
    return color_grade(x, edits.get('grading', {}))


def cpu_color_stage(x, edits, space=None):
    """``color_stage`` on the CPU threads (1.8.0)."""
    return in_strips(x, lambda block, *_: color_stage(block, edits, space))


def apply_hsl(rgb, values):
    if not np.any(values):
        return rgb
    hsv = cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2HSV)
    hue = hsv[..., 0].copy()
    centers = [c[1] for c in COLORS] + [360]
    controls = np.asarray(list(values) + [values[0]], dtype=np.float32)
    # Circular interpolation: exact control at each center, smooth adjacent transitions.
    dh = np.interp(hue, centers, controls[:, 0]) * .45
    ds = np.interp(hue, centers, controls[:, 1]) / 100
    dv = np.interp(hue, centers, controls[:, 2]) / 100
    hsv[..., 0] = (hue + dh) % 360
    hsv[..., 1] = np.clip(hsv[..., 1] * (1 + ds), 0, 1)
    hsv[..., 2] = np.clip(hsv[..., 2] * (2 ** dv), 0, 1)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)


def apply_curves(rgb, curves, mode='linear', tone=None):
    x = rgb
    if tone and tone != tone_curves.IDENTITY:
        # 1.4.1: the exposure curve's fine tone curve runs first, composed with the RGB curve.
        axis = np.linspace(0, 1, 4097)
        x = np.interp(x, axis, tone_curves.rgb_table(dict(curves=curves, curve_mode=mode, tone_curve=tone), axis)).astype(np.float32)
        curves = {c: p for c, p in curves.items() if c != 'RGB'}
    for channel, points in curves.items():
        if points == [[0., 0.], [1., 1.]]:
            continue
        axis = np.linspace(0, 1, 4097) if mode == 'smooth' else np.asarray(points)[:, 0]
        values = tone_curves.evaluate(points, axis, mode)
        if channel == 'RGB':
            x = np.interp(x, axis, values).astype(np.float32)
        else:
            x = x.copy()
            c = 'RGB'.index(channel)
            x[..., c] = np.interp(x[..., c], axis, values)
    return x


def mask_alpha(mask, shape, reference=None, area=None):
    """Coverage of a mask over a frame of ``shape``, or only over the block ``area`` of it."""
    h, w = shape[:2]
    area = area or Area(w, h, 0, 0, w, h)
    ah, aw = area.shape
    feather = mask['feather'] / 100
    if mask['kind'] in RASTER_KINDS:
        alpha = selection.raster_alpha(mask,shape,area)
        for stroke in mask.get('strokes',[]):
            brush = dict(mask,kind='brush',opacity=100,invert=False,strokes=[dict(stroke,erase=False)])
            paint = mask_alpha(brush,shape,area=area)
            alpha = alpha*(1-paint) if stroke.get('erase') else np.maximum(alpha,paint)
        if mask['invert']:
            alpha = 1-alpha
        return alpha * (mask['opacity']/100)
    if mask['kind'] == 'luminance':
        if reference is None or reference.shape[:2] != (ah, aw):
            raise ValueError(tr('亮度范围蒙版需要原片亮度作为参考。'))
        lum = reference[..., 0] * .2126 + reference[..., 1] * .7152 + reference[..., 2] * .0722
        lo, hi = np.array(mask.get('luminance_range', [50., 100.])) / 100
        falloff = max(.0001, mask.get('range_falloff', 20.) / 100)
        left = np.clip((lum - lo + falloff) / falloff, 0, 1)
        right = np.clip((hi + falloff - lum) / falloff, 0, 1)
        alpha = left * left * (3 - 2 * left) * right * right * (3 - 2 * right)
    elif mask['kind'] == 'brush':
        alpha = np.zeros((ah, aw), np.float32)
        for stroke in mask['strokes']:
            radius = max(1., stroke['radius'] * min(w, h))
            points = [(p[0] * (w - 1), p[1] * (h - 1)) for p in stroke['points']]
            stamps = []
            for i, p in enumerate(points):
                if i == 0:
                    stamps.append(p)
                else:
                    prev = points[i - 1]
                    count = max(1, int(np.hypot(p[0] - prev[0], p[1] - prev[1]) / max(1, radius * .25)))
                    stamps.extend((prev[0] + (p[0] - prev[0]) * j / count,
                                   prev[1] + (p[1] - prev[1]) * j / count) for j in range(1, count + 1))
            for cx, cy in stamps:
                x0, x1 = max(area.x0, int(cx - radius)), min(area.x1, int(cx + radius + 2))
                y0, y1 = max(area.y0, int(cy - radius)), min(area.y1, int(cy + radius + 2))
                if x0 >= x1 or y0 >= y1:
                    continue
                yy, xx = np.ogrid[y0:y1, x0:x1]
                distance = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / radius
                stamp = np.clip((1 - distance) / max(feather, .01), 0, 1)
                region = alpha[y0 - area.y0:y1 - area.y0, x0 - area.x0:x1 - area.x0]
                if stroke['erase']:
                    region *= (1 - stamp)
                else:
                    np.maximum(region, stamp, out=region)
    else:
        yy, xx = np.ogrid[area.y0:area.y1, area.x0:area.x1]
        xx, yy = xx / max(w - 1, 1), yy / max(h - 1, 1)
        sx, sy = mask['start']
        ex, ey = mask['end']
        if mask['kind'] == 'linear':
            dx, dy = ex - sx, ey - sy
            alpha = np.clip(((xx - sx) * dx + (yy - sy) * dy) / max(dx * dx + dy * dy, 1e-6), 0, 1)
            alpha = alpha * alpha * (3 - 2 * alpha)
        else:
            cx, cy = (sx + ex) / 2, (sy + ey) / 2
            rx, ry = max(abs(ex - sx) / 2, .001), max(abs(ey - sy) / 2, .001)
            distance = np.sqrt(((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2)
            alpha = np.clip((1 - distance) / max(feather, .01), 0, 1)
    alpha = alpha.astype(np.float32)
    if mask['invert']:
        alpha = 1 - alpha
    return alpha * (mask['opacity'] / 100)


def _key(*parts):
    return hashlib.blake2b(json.dumps(parts, sort_keys=True, default=str).encode('utf-8'), digest_size=16).hexdigest()


class _Uncached:
    def bind(self, source, detail_scale):
        pass

    def get(self, stage, key, fn):
        return fn()

    def alpha(self, key, fn):
        return fn()


class RenderCache:
    """Stage results of the last render of one source image (1.3.0).

    A slider only re-runs the stages downstream of it: e.g. HSL changes reuse the
    repaired / developed base, tonal and spatial detail results.  Entries are
    bound to the source array's identity and never mutated by the pipeline.
    """

    STAGES = ('lens', 'base', 'context', 'tonal', 'detail', 'global', 'reference')

    def __init__(self, max_bytes=512 * 2**20, alpha_bytes=192 * 2**20):
        self.max_bytes, self.alpha_bytes = max_bytes, alpha_bytes
        self.hits = self.misses = 0
        self.clear()

    def clear(self):
        self._source, self._scale = None, None
        self._stages, self._alphas = {}, {}

    def bind(self, source, detail_scale):
        current = self._source() if self._source is not None else None
        if current is not source or self._scale != detail_scale:
            self.clear()
            self._source, self._scale = weakref.ref(source), detail_scale

    def _stored(self):
        source = self._source() if self._source is not None else None
        seen, total = set(), 0
        for _, value in self._stages.values():
            if value is not source and id(value) not in seen:
                seen.add(id(value))
                total += value.nbytes
        return total

    def get(self, stage, key, fn):
        entry = self._stages.get(stage)
        if entry is not None and entry[0] == key:
            self.hits += 1
            return entry[1]
        self.misses += 1
        value = fn()
        self._stages.pop(stage, None)
        # Large full-resolution results may be disk-mapped; they count toward the budget too.
        if isinstance(value, np.ndarray):
            source = self._source() if self._source is not None else None
            free = value is source or any(value is v for _, v in self._stages.values())
            if free or self._stored() + value.nbytes <= self.max_bytes:
                self._stages[stage] = (key, value)
        return value

    def alpha(self, key, fn):
        if key in self._alphas:
            self.hits += 1
            value = self._alphas.pop(key)
        else:
            self.misses += 1
            value = fn()
        self._alphas[key] = value
        while len(self._alphas) > 1 and sum(v.nbytes for v in self._alphas.values()) > self.alpha_bytes:
            self._alphas.pop(next(iter(self._alphas)))
        return value


_UNCACHED = _Uncached()


def _mask_bounds(alpha):
    rows = np.flatnonzero(alpha.max(axis=1) > 0)
    if not len(rows):
        return None
    cols = np.flatnonzero(alpha[rows[0]:rows[-1] + 1].max(axis=0) > 0)
    return rows[0], rows[-1] + 1, cols[0], cols[-1] + 1


def apply_local(x, alpha, a, backend, detail_scale=1., reference_shape=None, version=1, space=None):
    """Blend one local adjustment in place, computing only the mask's padded bounding box.

    ``reference_shape`` is the whole frame when ``x`` is a block of it (1.4.0).  Process 2
    keeps colours pushed past white or out of gamut on hue instead of clipping channels."""
    bounds = _mask_bounds(alpha)
    if bounds is None:
        return x
    reference_shape = reference_shape or x.shape
    y0, y1, x0, x1 = bounds
    h, w = x.shape[:2]
    if a.get('dehaze', 0) > 0 or (y1 - y0) * (x1 - x0) > .6 * h * w:
        # Dehaze uses whole-frame statistics; large masks gain nothing from cropping.
        py0, py1, px0, px1 = 0, h, 0, w
    else:
        margin = spatial_margin(a, reference_shape, detail_scale)
        py0, py1 = max(0, y0 - margin), min(h, y1 + margin)
        px0, px1 = max(0, x0 - margin), min(w, x1 + margin)
    patch = x[py0:py1, px0:px1]
    spec = tone.mask_spec(space) if version == 2 else None
    linear = color.to_linear_srgb(patch, space) if version == 2 else to_linear(patch)
    local = details(backend.tonal(linear, a, spec), a, detail_scale, reference_shape, version, space)
    local = local[y0 - py0:y1 - py0, x0 - px0:x1 - px0]
    weight = alpha[y0:y1, x0:x1, None]
    region = x[y0:y1, x0:x1]
    # region · (1 − w) + local · w, with one temporary instead of three (same rounding).
    blended = region * (1 - weight)
    local = local * weight if np.may_share_memory(local, x) else np.multiply(local, weight, out=local)
    blended += local
    region[:] = blended
    return x


def _base(corrected, edits, rect=None):
    """Retouched, white-balanced frame (or block ``rect``) that the tone stage starts from.
    Process 1 clips it and applies the develop curve here; process 2 keeps it scene-linear.
    2.3.0: portrait retouching follows the retouching, on the block its faces need."""
    faces = portrait.active(edits.get('portrait'))
    if faces:
        h, w = corrected.shape[:2]
        area = portrait.needed(faces, rect or (0, 0, w, h), h, w)
        x = portrait.apply(retouch.apply(corrected, edits.get('retouch', []), area), faces, (h, w), area,
                           keep=rect is not None)
        if rect is not None:
            x = x[rect[1] - area[1]:rect[3] - area[1], rect[0] - area[0]:rect[2] - area[0]]
    else:
        x = retouch.apply(corrected, edits.get('retouch', []), rect)
    if process_version(edits) == 1:
        x = develop.apply(clip01(x), edits.get('develop', {}))
    gain = _gain(edits)
    return x if np.all(gain == 1) else x * gain


def process(source, edits, backend=None, apply_crop=True, detail_scale=1., _stream=True, cache=None,
            tone_context=None, space=None):
    """The edited photograph as display values 0–1 of the output colour space ``space`` (a key of
    ``color.SPACES``; sRGB by default).  Process 2 maps its unclipped colours into that space;
    process 1 is rendered in sRGB and converted.  ``tone_context`` (process 2) supplies the local
    tone-mapping coefficients of the whole frame when ``source`` is a strip of it."""
    backend = backend or Backend('cpu')
    space = color.space(space) if color.wide(space) else None
    large_image.validate_size(source.shape)
    if _stream and source.nbytes>large_image.MAP_BYTES:
        # 1.3.1: a cached original-resolution render (e.g. 24 MP) keeps its stages when about
        # four of them fit the cache budget and memory; larger images stream strip by strip.
        cached = (cache is not None and source.nbytes * 4 <= cache.max_bytes
                  and large_image.fits_in_memory(source.shape))
        if not cached:
            return large_image.process(source,edits,backend,apply_crop,detail_scale,cache,space)
    cache = cache if cache is not None else _UNCACHED
    cache.bind(source, detail_scale)
    a = edits['adjustments']
    version = process_version(edits)
    # Rotate at output only: mask / crop coordinates always refer to the original image.
    develop_settings = edits.get('develop', {})
    # 1.5.1: lens corrections come first; retouching, masks and crop refer to the corrected frame.
    lens_key = lens.key(edits.get('lens'))
    corrected = cache.get('lens', _key(lens_key, version), lambda: lens.correct(source, edits)) if lens_key else source
    base_key = _key(edits.get('wb_gain', [1., 1., 1.]), edits.get('white_balance', {}),
                    edits.get('retouch', []), develop_settings, lens_key, version,
                    portrait.active(edits.get('portrait')))
    balanced = cache.get('base', base_key, lambda: _base(corrected, edits))
    spec = None
    if version == 2:
        context = tone_context
        if context is None and tone.needs_context(a):
            context = cache.get('context', _key(base_key, a['temperature'], a['tint']), lambda: tone.context(balanced, a))
        spec = tone.spec(edits, context, space=space)
    output = space.key if space is not None else 'srgb'
    tonal_key = _key(base_key, {k: a.get(k, 0) for k in TONAL_KEYS}, tone_context is not None, output)
    color_key = _key(a.get('saturation', 0), a.get('vibrance', 0), edits['hsl'], edits['curves'],
                     edits.get('tone_curve'), edits.get('curve_mode', 'linear'), edits.get('monochrome', False),
                     edits.get('grading', {}), backend.gpu_pointwise, backend.gpu_version2)
    # 2.3.0: without a cache (exports) every stage belongs to this call alone: each frame-sized
    # intermediate is let go as soon as the next stage exists, so a 61 MP export peaks well below
    # the ~140 bytes per pixel it needed when all of them stayed alive to the end.
    owned = cache is _UNCACHED
    masks = [m for m in edits['masks'] if m['enabled'] and any(m['adjustments'].values())]
    luminance = any(m['kind'] == 'luminance' for m in masks)
    if owned and lens_key and not luminance:
        corrected = None
    if (backend.gpu_version2 if version == 2 else backend.gpu_pointwise) and not has_spatial(a) and space is None:
        x = cache.get('global', _key(tonal_key, 'fused', color_key), lambda: backend.fused(balanced, edits, spec))
    else:
        tonal = cache.get('tonal', tonal_key, lambda: backend.tonal(balanced, a, spec))
        if owned:
            balanced = None
        detail_key = _key(tonal_key, {k: a.get(k, 0) for k in SPATIAL_KEYS}, detail_scale)
        if has_spatial(a):
            tonal = cache.get('detail', detail_key, lambda: spatial_details(tonal, a, detail_scale))
        x = cache.get('global', _key(detail_key, color_key), lambda: backend.color(tonal, edits, space if version == 2 else None))
        tonal = None
    balanced = None
    if masks:
        reference_key = _key(develop_settings, lens_key, version, edits.get('retouch', []))
        mask_reference = cache.get('reference', reference_key,
                                   lambda: develop_view(retouch.apply(corrected, edits.get('retouch', [])), edits)) \
            if luminance else None
        corrected = None
        if not owned:
            x = x.copy()  # stage results are shared with the cache
        for mask in masks:
            geometry = {k: v for k, v in mask.items() if k not in ('adjustments', 'name', 'enabled')}
            alpha_key = _key(geometry, x.shape, reference_key if mask['kind'] == 'luminance' else '')
            alpha = cache.alpha(alpha_key, lambda: mask_alpha(mask, x.shape, mask_reference))
            apply_local(x, alpha, mask['adjustments'], backend, detail_scale, version=version,
                        space=space if version == 2 else None)
    # 1.7.0: the creative LUT acts on the finished colour, before vignette and grain.
    x = lut.apply(x, edits.get('lut'), space if version == 2 else None)
    x = finishing(x, edits.get('effects', {}), edits.get('crop'))
    if apply_crop:
        x = crop_rotate(x, edits)
    if space is not None and version == 1:
        x = convert_display(x, space)
    if owned:
        x = np.ascontiguousarray(x, dtype=np.float32)
        return np.clip(x, 0, 1, out=x)
    return np.ascontiguousarray(np.clip(x, 0, 1), dtype=np.float32)


def convert_display(srgb, space):
    """Display sRGB → display values of the output colour space (sRGB fits inside P3 and Adobe
    RGB, so nothing clips): process 1 renders in sRGB and is only re-encoded."""
    return color.reencode(srgb, space)


def _gain(edits):
    return np.asarray(edits.get('wb_gain', [1., 1., 1.]), np.float32) * white_balance.gains(edits.get('white_balance', {}))


def tone_context_for(source, edits):
    """Process 2 local tone-mapping coefficients exactly as ``process(source, edits)`` derives
    them, or None (1.6.0)."""
    a = edits['adjustments']
    if process_version(edits) != 2 or not tone.needs_context(a):
        return None
    return tone.context(_base(lens.correct(source, edits), edits), a)


def dehaze_context_for(source, edits, backend=None, detail_scale=1., tone_context=None):
    """Dehaze statistics exactly as ``process(source, edits)`` derives them, or None (1.4.0)."""
    a = edits['adjustments']
    if a.get('dehaze', 0) <= 0:
        return None
    backend = backend or Backend('cpu')
    balanced = _base(lens.correct(source, edits), edits)
    spec = None
    if process_version(edits) == 2:
        spec = tone.spec(edits, tone_context if tone_context is not None else tone.context(balanced, a))
    tonal = np.ascontiguousarray(backend.tonal(balanced, a, spec), dtype=np.float32)
    return dehaze_context(reduce_noise(tonal, a), a['dehaze'])


def process_region(source, edits, backend=None, rect=None, detail_scale=1., dehaze_context=None, check=None,
                   tone_context=None, space=None):
    """``process(source, edits, apply_crop=False)[y0:y1, x0:x1]`` for ``rect = (x0, y0, x1, y1)`` (1.4.0).

    Neighbourhood tools read a margin around the block; retouching, masks, vignette and grain are
    evaluated in frame coordinates, so the block matches the whole-frame render.  Dehaze uses the
    statistics of ``dehaze_context`` and process 2 the local tone mapping of ``tone_context`` (by
    default those of the whole ``source``).  ``check`` is called between stages and may raise to
    abandon a stale render.
    """
    backend = backend or Backend('cpu')
    space = color.space(space) if color.wide(space) else None
    check = check or (lambda: None)
    h, w = source.shape[:2]
    target = Area(w, h, *(rect or (0, 0, w, h)))
    a = edits['adjustments']
    masks = [m for m in edits['masks'] if m['enabled'] and any(m['adjustments'].values())]
    margin = spatial_margin(a, (h, w), detail_scale) + \
        max([spatial_margin(m['adjustments'], (h, w), detail_scale) for m in masks], default=0)
    area = target.grow(margin)
    version = process_version(edits)
    if version == 2 and tone_context is None and tone.needs_context(a):
        tone_context = tone_context_for(source, edits)
    if a.get('dehaze', 0) > 0 and dehaze_context is None:
        dehaze_context = dehaze_context_for(source, edits, backend, detail_scale, tone_context)
    corrected = lens.view(source, edits)  # blocks of the lens-corrected frame on demand (1.5.1)
    balanced = _base(corrected, edits, (area.x0, area.y0, area.x1, area.y1))
    spec = tone.spec(edits, tone_context, area, space) if version == 2 else None
    check()
    if (backend.gpu_version2 if version == 2 else backend.gpu_pointwise) and not has_spatial(a) and space is None:
        x = backend.fused(balanced, edits, spec)
    else:
        x = backend.tonal(balanced, a, spec)
        if has_spatial(a):
            check()
            x = spatial_details(x, a, detail_scale, (h, w), dehaze_context, area)
        check()
        x = backend.color(x, edits, space if version == 2 else None)
    if masks:
        reference = develop_view(retouch.apply(corrected, edits.get('retouch', []), (area.x0, area.y0, area.x1, area.y1)), edits) \
            if any(m['kind'] == 'luminance' for m in masks) else None
        x = x.copy()
        for mask in masks:
            check()
            apply_local(x, mask_alpha(mask, (h, w), reference, area), mask['adjustments'], backend, detail_scale, (h, w),
                        version, space if version == 2 else None)
    x = lut.apply(x, edits.get('lut'), space if version == 2 else None)
    x = finishing(x, edits.get('effects', {}), edits.get('crop'), area)
    x = x[area.inner(target)]
    if space is not None and version == 1:
        x = convert_display(x, space)
    return np.ascontiguousarray(np.clip(x, 0, 1), dtype=np.float32)


def crop_bounds(edits, width, height):
    """Pixel rectangle (x0, y0, x1, y1) that ``crop_rotate`` keeps of a width × height frame."""
    if not edits.get('crop'):
        return 0, 0, width, height
    a, b, c, d = edits['crop']
    x0, y0 = min(width - 1, int(a * width)), min(height - 1, int(b * height))
    return x0, y0, max(x0 + 1, min(width, round(c * width))), max(y0 + 1, min(height, round(d * height)))


def display_size(edits, size, final=True):
    """Width × height of a frame of ``size`` after ``crop_rotate`` (``final``) or as is."""
    if not final:
        return tuple(size)
    x0, y0, x1, y1 = crop_bounds(edits, *size)
    return (y1 - y0, x1 - x0) if edits.get('rotation', 0) % 2 else (x1 - x0, y1 - y0)


def _straighten_matrix(angle, width, height):
    theta = np.deg2rad(abs(angle))
    scale = max(np.cos(theta) + (height / width) * np.sin(theta), np.cos(theta) + (width / height) * np.sin(theta))
    return cv2.getRotationMatrix2D(((width - 1) / 2, (height - 1) / 2), angle, scale)


def display_block(render, edits, size, rect, final=True):
    """Block ``rect`` of ``crop_rotate(frame, edits)`` (``final``) or of the frame itself, where
    ``render((x0, y0, x1, y1))`` returns blocks of the width × height frame (1.4.0)."""
    if not final:
        return render(tuple(rect))
    width, height = size
    cx0, cy0, cx1, cy1 = crop_bounds(edits, width, height)
    cw, ch = cx1 - cx0, cy1 - cy0
    dx0, dy0, dx1, dy1 = rect
    turns = edits.get('rotation', 0) % 4
    # 2.3.0: a mirrored output's block comes from the mirrored place of the unmirrored one.
    horizontal, vertical = (edits.get('flip') or (False, False))[:2]
    ow, oh = (ch, cw) if turns % 2 else (cw, ch)
    if horizontal:
        dx0, dx1 = ow - dx1, ow - dx0
    if vertical:
        dy0, dy1 = oh - dy1, oh - dy0
    # Pre-rotation rectangle of np.rot90(x, -turns).
    ux0, uy0, ux1, uy1 = [(dx0, dy0, dx1, dy1), (dy0, ch - dx1, dy1, ch - dx0),
                          (cw - dx1, ch - dy1, cw - dx0, ch - dy0), (cw - dy1, dx0, cw - dy0, dx1)][turns]
    angle = edits.get('straighten', 0)
    if abs(angle) > .001:
        inverse = cv2.invertAffineTransform(_straighten_matrix(angle, cw, ch))
        corners = np.array([[ux0, uy0], [ux1 - 1, uy0], [ux0, uy1 - 1], [ux1 - 1, uy1 - 1]], float)
        points = corners @ inverse[:, :2].T + inverse[:, 2]
        # Bicubic taps reach one pixel before and two after the sample position.
        sx0 = int(np.clip(np.floor(points[:, 0].min()) - 2, 0, cw - 1))
        sy0 = int(np.clip(np.floor(points[:, 1].min()) - 2, 0, ch - 1))
        sx1 = int(np.clip(np.floor(points[:, 0].max()) + 4, sx0 + 1, cw))
        sy1 = int(np.clip(np.floor(points[:, 1].max()) + 4, sy0 + 1, ch))
        block = render((cx0 + sx0, cy0 + sy0, cx0 + sx1, cy0 + sy1))
        shifted = inverse.copy()
        shifted[:, 2] += inverse[:, :2] @ [ux0, uy0] - np.array([sx0, sy0], float)
        x = cv2.warpAffine(block, shifted, (ux1 - ux0, uy1 - uy0), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
                           borderMode=cv2.BORDER_REPLICATE)
    else:
        x = render((cx0 + ux0, cy0 + uy0, cx0 + ux1, cy0 + uy1))
    return np.ascontiguousarray(flipped(np.rot90(x, -turns), edits))


def render_display(source, edits, backend, rect, final=False, detail_scale=1., kind='edited',
                   dehaze_context=None, check=None, tone_context=None):
    """Displayed block ``rect`` of the edited photograph or of its developed original (1.4.0)."""
    if kind == 'original':
        def render(r):
            return develop_view(source[r[1]:r[3], r[0]:r[2]], edits)
    else:
        def render(r):
            return process_region(source, edits, backend, r, detail_scale, dehaze_context, check, tone_context)
    return display_block(render, edits, (source.shape[1], source.shape[0]), rect, final)


def color_grade(rgb, grading):
    """Three tonal wheels with luminance-neutral tint vectors and soft weights."""
    if not any(grading.get(z, [0, 0])[1] for z in ('shadows', 'midtones', 'highlights')):
        return rgb
    import colorsys
    lum = rgb[..., 0] * .2126 + rgb[..., 1] * .7152 + rgb[..., 2] * .0722
    tone = np.clip(lum + grading.get('balance', 0) / 300, 0, 1)
    weights = [(1 - tone) ** 2, 2 * tone * (1 - tone), tone ** 2]
    out = rgb.copy()
    protection = .2 + .8 * np.sin(np.pi * np.clip(lum, 0, 1))
    for zone, weight in zip(('shadows', 'midtones', 'highlights'), weights):
        hue, strength = grading.get(zone, [0, 0])
        color = np.asarray(colorsys.hsv_to_rgb((hue % 360) / 360, 1, 1), np.float32)
        color -= np.dot(color, [.2126, .7152, .0722])
        out += (weight * protection * strength / 350)[..., None] * color
    return np.clip(out, 0, 1)


def finishing(rgb, settings, crop=None, area=None):
    """Vignette and grain in frame coordinates; ``rgb`` may be the block ``area`` of the frame."""
    vignette, grain = settings.get('vignette', 0), settings.get('grain', 0)
    if not vignette and not grain:
        return rgb
    area = area or Area(rgb.shape[1], rgb.shape[0], 0, 0, rgb.shape[1], rgb.shape[0])
    h, w = area.height, area.width
    x = rgb.copy()
    if vignette:
        a, b, c, d = crop or [0, 0, 1, 1]
        yy, xx = np.ogrid[area.y0:area.y1, area.x0:area.x1]
        nx = (xx / max(w - 1, 1) - (a + c) / 2) / max((c - a) / 2, .001)
        ny = (yy / max(h - 1, 1) - (b + d) / 2) / max((d - b) / 2, .001)
        radius = np.sqrt(nx * nx + ny * ny) / 1.41421356
        midpoint = .05 + settings.get('midpoint', 50) / 100 * .75
        softness = .08 + settings.get('feather', 70) / 100 * .72
        edge = np.clip((radius - midpoint) / softness, 0, 1)
        edge = edge * edge * (3 - 2 * edge)
        if vignette < 0:
            x *= (2 ** (edge * vignette / 55))[..., None]
        else:
            x += (1 - x) * (edge * vignette / 170)[..., None]
    if grain:
        # A deterministic image-space grain field; slider updates never flicker.
        cells = int(1600 / (1 + settings.get('grain_size', 30) / 20))
        gh, gw = max(4, round(cells * h / max(h, w))), max(4, round(cells * w / max(h, w)))
        noise = np.random.default_rng(17031).normal(0, 1, (gh, gw)).astype(np.float32)
        if area.shape == (h, w):
            noise = cv2.resize(noise, (w, h), interpolation=cv2.INTER_LINEAR)
        else:
            noise = resize_region(noise, (w, h), area)
        lum = np.mean(x, axis=2)
        response = .35 + .65 * (4 * lum * (1 - lum))
        x += (noise * response * grain / 2200)[..., None]
    return np.clip(x, 0, 1)


def auto_tone(source, gains=None):
    sample = resize_limit(source, 500)
    if gains is not None:
        sample = sample * np.asarray(gains, dtype=np.float32)
    lum = sample[..., 0] * .2126 + sample[..., 1] * .7152 + sample[..., 2] * .0722
    dark, mid, light = np.percentile(lum, [5, 50, 98])
    if light < 1e-5:
        return dict(exposure=0., shadows=0., highlights=0., blacks=0., whites=0., contrast=0.)
    exposure = float(np.clip(np.log2(.18 / max(mid, .003)), -2.5, 2.5))
    exposure = min(exposure, float(np.log2(1.6 / max(light, .01))))
    high_after, low_after = light * 2 ** exposure, dark * 2 ** exposure
    return dict(exposure=round(exposure, 2), shadows=round(float(np.clip((.05 - low_after) * 550, 0, 40))),
                highlights=round(float(np.clip((.7 - high_after) * 65, -65, 0))),
                blacks=-5., whites=0., contrast=5.)


def auto_tone_for(source, edits):
    """Automatic exposure and tone sliders for the photo's process version."""
    if process_version(edits) == 2:
        return tone.auto_tone(source, edits.get('develop', {}), _gain(edits))
    return auto_tone(develop.apply(clip01(source), edits.get('develop', {})), edits.get('wb_gain'))


def sample_white_balance(source, position):
    h, w = source.shape[:2]
    x, y = round(position[0] * (w - 1)), round(position[1] * (h - 1))
    radius = max(2, round(min(h, w) / 150))
    patch = source[max(0, y - radius):min(h, y + radius + 1), max(0, x - radius):min(w, x + radius + 1)]
    sample = np.median(patch, axis=(0, 1))
    if np.min(sample) < .002 or np.max(sample) >= .985:
        raise ValueError(tr('这个区域太暗或已过曝，请选择有细节的中性灰／白色区域。'))
    target = float(sample @ np.array([.2126, .7152, .0722]))
    return np.clip(target / sample, .125, 8).astype(float).tolist()


def flipped(image, edits):
    """2.3.0: the output mirrored as ``edits['flip'] = [horizontal, vertical]`` asks, after the
    quarter turns (so it mirrors what is seen)."""
    horizontal, vertical = (edits.get('flip') or (False, False))[:2]
    if horizontal:
        image = image[:, ::-1]
    if vertical:
        image = image[::-1]
    return image


def crop_rotate(image, edits):
    x = image
    if edits['crop']:
        x0, y0, x1, y1 = crop_bounds(edits, x.shape[1], x.shape[0])
        x = x[y0:y1, x0:x1]
    angle = edits.get('straighten', 0)
    if abs(angle) > .001:
        h, w = x.shape[:2]
        # Enlarge the rotated image to cover all output corners, preserving crop ratio.
        matrix = _straighten_matrix(angle, w, h)
        x = cv2.warpAffine(x, matrix, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return np.ascontiguousarray(flipped(np.rot90(x, -edits['rotation']), edits))


def super_resolve(rgb, scale=2, model_path=None, use_cuda=True, progress=None, cancel=None, *, region=None):
    h, w = rgb.shape[:2]
    if scale not in (1, 2, 4):
        raise ValueError(tr('仅支持 1×、2× 或 4×。'))
    if region is not None and model_path != ':builtin:':
        raise ValueError(tr('无效预览区域。'))
    if region is None and h * w * scale * scale > MAX_EXPORT_PIXELS:
        raise ValueError(tr('放大后超过 4 亿像素，请先裁切或降低倍数。'))
    if scale == 1:
        return rgb, tr('原始尺寸')
    if cancel is not None and cancel.is_set():
        raise InterruptedError(tr('已取消增强'))
    if model_path == ':quality:':
        from .restoration import super_resolution
        return super_resolution(rgb,scale,use_cuda,progress,cancel)
    if model_path == ':builtin:':
        from . import ai_models
        path = ai_models.path('realesr-general-x4v3.onnx')
        if not path.exists():
            raise FileNotFoundError(tr('内置增强模型缺失，请重新解压完整软件包。'))
        return onnx_super_resolve(rgb, scale, path, use_cuda, progress, cancel, native_scale=4, region=region)
    if model_path:
        return onnx_super_resolve(rgb, scale, model_path, use_cuda, progress, cancel)
    # Classical single-image iterative back projection (not a neural model).
    out = cv2.resize(rgb, (w * scale, h * scale), interpolation=cv2.INTER_LANCZOS4)
    for _ in range(3):
        error = rgb - cv2.resize(out, (w, h), interpolation=cv2.INTER_AREA)
        out += .65 * cv2.resize(error, (w * scale, h * scale), interpolation=cv2.INTER_CUBIC)
    return np.clip(out, 0, 1), tr('Lanczos + 迭代反投影 · CPU')


def onnx_super_resolve(rgb, scale, path, use_cuda, progress=None, cancel=None, native_scale=None, region=None):
    sess = compute.session(path,use_cuda)
    inp = sess.get_inputs()
    if len(inp) != 1 or inp[0].type != 'tensor(float)' or len(inp[0].shape) != 4:
        raise ValueError(tr('模型需为单输入 float32 NCHW RGB，范围 0–1。'))
    if isinstance(inp[0].shape[1], int) and inp[0].shape[1] != 3:
        raise ValueError(tr('模型输入需为 3 通道 RGB。'))
    if any(isinstance(n, int) for n in inp[0].shape[2:]):
        raise ValueError(tr('分块超分要求模型支持动态宽高，当前模型为固定尺寸。'))
    h, w = rgb.shape[:2]
    x0, y0, x1, y1 = region or (0, 0, w, h)
    if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h):
        raise ValueError(tr('无效预览区域。'))
    shape = ((y1-y0)*scale, (x1-x0)*scale, 3)
    large_image.validate_size(shape)
    out = large_image.allocate(shape)
    native = native_scale or scale
    tile, pad = 192, 40
    ys, xs = range(y0//tile*tile, y1, tile), range(x0//tile*tile, x1, tile)
    total = len(ys) * len(xs)
    done = 0
    for y in ys:
        for x in xs:
            if cancel is not None and cancel.is_set():
                raise InterruptedError(tr('已取消增强'))
            ey, ex = min(h, y + tile), min(w, x + tile)
            sy, sx = max(0, y - pad), max(0, x - pad)
            ty, tx = min(h, ey + pad), min(w, ex + pad)
            block = rgb[sy:ty, sx:tx].transpose(2, 0, 1)[None].copy()
            predicted = sess.run(None, {inp[0].name: block})[0]
            expected = (1, 3, (ty - sy) * native, (tx - sx) * native)
            if predicted.shape != expected:
                raise ValueError(tr('模型输出尺寸 {shape} 与所选 {scale}× 不匹配。', shape=predicted.shape, scale=scale))
            predicted = predicted[0].transpose(1, 2, 0)
            if not np.isfinite(predicted).all():
                raise ValueError(tr('超分模型返回无效像素。'))
            if native != scale:
                predicted = cv2.resize(predicted, ((tx - sx) * scale, (ty - sy) * scale), interpolation=cv2.INTER_AREA)
            a, b, c, d = max(x,x0), max(y,y0), min(ex,x1), min(ey,y1)
            out[(b-y0)*scale:(d-y0)*scale, (a-x0)*scale:(c-x0)*scale] = \
                predicted[(b-sy)*scale:(d-sy)*scale, (a-sx)*scale:(c-sx)*scale]
            done += 1
            if progress:
                progress(done, total)
    label = 'Real-ESRGAN · ' if native_scale else 'ONNX · '
    provider = sess.get_providers()[0]
    if use_cuda and provider == 'CPUExecutionProvider':
        label += tr('GPU 不可用，')
    return np.clip(out, 0, 1, out=out), label + provider


class Exported(NamedTuple):
    """What ``export_image`` wrote: problems worth telling the user, the JPEG quality used and
    the file size in bytes."""
    notes: tuple = ()
    quality: int | None = None
    size: int = 0


#: Lowest JPEG quality the file-size limit may choose.
JPEG_MIN_QUALITY = 10


def _jpeg(image, quality, options, subsampling=0):
    import io
    buffer = io.BytesIO()
    image.save(buffer, 'JPEG', quality=quality, subsampling=subsampling, **options)
    return buffer.getvalue()


def _fit_jpeg(image, quality, budget, options):
    """The highest JPEG quality ≤ ``quality`` whose file fits ``budget`` bytes (binary search),
    as ``(encoded bytes, quality, fits)``; the lowest quality's bytes when none fits.

    A file that fits at the requested quality keeps LUMEN's 4:4:4 chroma; once the limit has to
    lower the quality, chroma is subsampled 4:2:0, which at the same size leaves far more
    quality for the detail the eye sees."""
    data = _jpeg(image, quality, options)
    if len(data) <= budget:
        return data, quality, True
    low, high, best = JPEG_MIN_QUALITY, quality, None
    while low <= high:
        middle = (low + high) // 2
        candidate = _jpeg(image, middle, options, 2)
        if len(candidate) <= budget:
            best, low = (candidate, middle), middle + 1
        else:
            high = middle - 1
    if best is not None:
        return best[0], best[1], True
    return _jpeg(image, JPEG_MIN_QUALITY, options, 2), JPEG_MIN_QUALITY, False


def export_provenance(source, info, edits):
    """What an exported DNG / TIFF records about how it was made (2.3.1): the original's name and
    its lens facts (``lens.copy_record``), so reopening the export neither loses the lens nor
    corrects it twice.  None when the photo has no lens data."""
    record = lens.copy_record((info or {}).get('lens_exif'), edits, (info or {}).get('lens_match'))
    return dict(operation='export', source=Path(source).name, lens=record) if record else None


def export_image(path, rgb, quality=95, photo=None, provenance=None, metadata=None, space=None, max_kb=None):
    """Atomic export; TIFF and DNG keep 16-bit precision.  Returns an ``Exported``.

    ``rgb`` holds display values of the output colour space ``space`` (``color.SPACES``; sRGB by
    default), whose ICC profile is embedded (DNG: its primaries in ColorMatrix1).
    ``metadata = dict(source=<original photo>, location=bool)`` copies the original's EXIF,
    IPTC and XMP into the file before it appears (1.6.1, GitHub issue #5).  ``max_kb`` limits a
    JPEG to that many KB, metadata included, by lowering the quality (never below
    ``JPEG_MIN_QUALITY``).  The picture is exported even when the metadata or the size limit
    cannot be honoured; ``notes`` says why."""
    path = Path(path)
    ext = path.suffix.lower()
    if ext not in {'.jpg', '.jpeg', '.png', '.tif', '.tiff', '.dng'}:
        raise ValueError(tr('请选择 JPEG、PNG、TIFF 或 DNG 格式。'))
    large_image.validate_size(rgb.shape)
    if not large_image.finite(rgb):
        raise ValueError(tr('图像包含无效像素。'))
    from . import icc
    temp = path.with_name(path.stem + '.lumen-tmp' + ext)
    notes, used = [], None
    jpeg = ext in {'.jpg', '.jpeg'}
    limit = int(max_kb) * 1024 if jpeg and max_kb else 0

    def copy_metadata():
        if not (metadata and metadata.get('source')):
            return ''
        note = photo_metadata.copy_from(metadata['source'], temp, metadata.get('location', True),
                                        photo_metadata.position(photo or {}))
        if note:
            log.warning('metadata of %s not copied into %s: %s', metadata['source'], path.name, note)
        return note
    try:
        if ext == '.dng':
            dng.write(temp, rgb, photo, provenance, space)
        elif ext in {'.tif', '.tiff'}:
            import tifffile
            profile = icc.profile(space)
            tifffile.imwrite(str(temp), large_image.encode_strips(rgb),shape=rgb.shape,dtype=np.uint16,
                             rowsperstrip=large_image.STRIP_ROWS,photometric='rgb', metadata=None,
                             description=photo_metadata.description(photo,provenance) if photo is not None else None,
                             extratags=[(34675, 'B', len(profile), profile, False)])
        else:
            data=large_image.allocate(rgb.shape,np.uint8)
            for y,block in large_image.strips(rgb):data[y:y+len(block)]=np.round(np.clip(block,0,1)*255).astype(np.uint8)
            image = Image.fromarray(data)
            options = dict(icc_profile=icc.profile(space))
            if limit:
                encoded, used, fits = _fit_jpeg(image, quality, limit, options)
                temp.write_bytes(encoded)
            elif jpeg:
                used = quality
                image.save(temp, quality=quality, subsampling=0, **options)
            else:
                image.save(temp, **options)
        note = copy_metadata()
        if limit and not note and temp.stat().st_size > limit and used > JPEG_MIN_QUALITY:
            # The copied metadata pushed the file over: fit the picture into what is left.
            overhead = temp.stat().st_size - len(encoded)
            encoded, used, fits = _fit_jpeg(image, used, max(1, limit - overhead), options)
            temp.write_bytes(encoded)
            note = copy_metadata()
        if note:
            notes.append(tr('未能写入原片元数据：') + note)
        size = temp.stat().st_size
        if limit and size > limit:
            notes.append(tr('无法压缩到 {limit} KB 以内：最低质量 {quality} 时为 {size} KB，可缩小尺寸后再导出。',
                            limit=int(max_kb), quality=used, size=-(-size // 1024)))
        os.replace(temp, path)
        return Exported(tuple(notes), used, size)
    finally:
        if temp.exists():
            temp.unlink()
