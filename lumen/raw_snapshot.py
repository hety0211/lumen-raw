"""Private ABI for the LibRaw 202611 snapshot. rawpy keeps its own library."""
import ctypes as C
from functools import lru_cache
import logging
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

FOLDER = Path(__file__).resolve().parents[1] / 'assets' / 'raw23'
log = logging.getLogger(__name__)
_FIELDS = ('width height left_margin top_margin flip crop_left_margin crop_top_margin '
           'crop_width crop_height cols rows').split()


class _Frame(C.Structure):
    _fields_ = [(k, C.c_int) for k in _FIELDS] + [('gains', C.c_float * 4), ('xyz', C.c_float * 12)]


def library_path():
    if sys.platform == 'darwin':
        return FOLDER / 'liblumen_raw23.dylib'
    if os.name == 'nt':
        return FOLDER / 'lumen_raw23.dll'
    return None


def available():
    path = library_path()
    return os.getenv('LUMEN_RAW23', '1') != '0' and path is not None and path.is_file()


def _filename(path):
    path = str(Path(path).resolve())
    return os.fsencode(path) if sys.platform == 'darwin' else path


@lru_cache(maxsize=1)
def _library():
    lib = C.CDLL(str(library_path()))
    path_type = C.c_char_p if sys.platform == 'darwin' else C.c_wchar_p
    lib.lumen_open.argtypes = path_type, C.c_int, C.c_int, C.POINTER(_Frame)
    lib.lumen_open.restype = C.c_void_p
    lib.lumen_pixels.argtypes = C.c_void_p, C.c_void_p, C.c_size_t
    lib.lumen_pixels.restype = C.c_int
    lib.lumen_thumb.argtypes = C.c_void_p, C.POINTER(C.c_void_p)
    lib.lumen_thumb.restype = C.c_int
    lib.lumen_close.argtypes = (C.c_void_p,)
    lib.lumen_close.restype = None
    return lib


class Header:
    def __init__(self, frame):
        self.sizes = SimpleNamespace(**{k: getattr(frame, k) for k in _FIELDS})
        x = frame.crop_left_margin - frame.left_margin
        y = frame.crop_top_margin - frame.top_margin
        w, h = frame.crop_width, frame.crop_height
        self.camera_crop = (x, y, w, h) if (0 <= x < x+w <= frame.width and
                                             0 <= y < y+h <= frame.height) else None
        self.camera_whitebalance = list(frame.gains)


class SensorFrame(Header):
    num_colors = 3

    def __init__(self, lib, handle, frame):
        super().__init__(frame)
        self.lib, self.handle = lib, handle
        self.rgb_xyz_matrix = np.array(frame.xyz, dtype=np.float32).reshape(4, 3)
        if not np.isfinite(self.rgb_xyz_matrix).all() or not np.any(self.rgb_xyz_matrix):
            raise ValueError('Missing sensor matrix')
        self.pixels = np.empty((frame.rows, frame.cols, 3), dtype=np.uint16)
        if lib.lumen_pixels(handle, self.pixels.ctypes.data, self.pixels.nbytes):
            raise ValueError('Invalid sensor data')

    def extract_thumb(self):
        data = C.c_void_p()
        size = self.lib.lumen_thumb(self.handle, C.byref(data))
        if not size:
            raise ValueError('No embedded JPEG')
        return SimpleNamespace(data=C.string_at(data, size))

    def close(self):
        if self.handle:
            self.lib.lumen_close(self.handle)
            self.handle = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def sony_preview(path):
    """ARW6: extract the camera JPEG without unpacking any sensor pixels."""
    if not available():
        return None
    try:
        lib = _library()
        frame = _Frame()
        handle = lib.lumen_open(_filename(path), 1, -1, C.byref(frame))
        if not handle:
            return None
        try:
            data = C.c_void_p()
            count = lib.lumen_thumb(handle, C.byref(data))
            if not count or not data:
                return None
            jpeg = C.string_at(data, count)
            crop = Header(frame).camera_crop
            size = crop[2:] if crop else (frame.width, frame.height)
            # Reject thumbnail-only streams. ExifTool may find a larger one.
            import io
            from PIL import Image
            with Image.open(io.BytesIO(jpeg)) as thumb:
                if thumb.width * thumb.height < .5 * size[0] * size[1]:
                    return None
            return jpeg, frame.flip, size
        finally:
            lib.lumen_close(handle)
    except (OSError, AttributeError, ValueError):
        log.debug('ARW6 preview unavailable', exc_info=True)
        return None


def header(path):
    if Path(path).suffix.lower() in ('.arw', '.nef'):
        return open_sensor(path, False, metadata_only=True)
    return None


def open_sensor(path, half, *, metadata_only=False):
    """Only accept validated ARW6 or Nikon HE decoder output. None keeps the previous fallback."""
    if not available():
        return None
    try:
        lib = _library()
        frame = _Frame()
        handle = lib.lumen_open(_filename(path), Path(path).suffix.lower() == '.arw',
                                -1 if metadata_only else int(bool(half)), C.byref(frame))
        if not handle:
            return None
        if metadata_only:
            lib.lumen_close(handle)
            return Header(frame)
        try:
            return SensorFrame(lib, handle, frame)
        except BaseException:
            lib.lumen_close(handle)
            raise
    except (OSError, AttributeError, ValueError):
        log.warning('Cannot decode with LibRaw 202611', exc_info=True)
        return None
