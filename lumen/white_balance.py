"""Read-only camera metadata and temperature corrections relative to as-shot WB."""
import collections
import json
import os
import shutil
import subprocess
import threading
from pathlib import Path
import numpy as np
from .i18n import tr

#: ExifTool reads a 45–61 MP RAW for about 0.4 s (Perl start, file parse).  The same file is
#: read again when 100 % detail decodes the full RAW or another consumer asks for metadata, so
#: successful results are cached by path, size and modification time.
METADATA_CACHE_ITEMS = 64
_metadata_cache = collections.OrderedDict()
_metadata_lock = threading.Lock()


def clear_metadata_cache():
    """Forget cached ExifTool metadata (for tests and diagnostics)."""
    with _metadata_lock:
        _metadata_cache.clear()


def _metadata_key(path):
    try:
        resolved = Path(path).resolve()
        status = resolved.stat()
    except OSError:
        return None
    return str(resolved), status.st_size, status.st_mtime_ns


def exiftool():
    """Command prefix for the bundled ExifTool, or ``None`` when it is not installed.

    Windows uses the standalone ``exiftool.exe``.  macOS runs the pure-Perl
    Image-ExifTool distribution in ``assets/exiftool/unix`` with the system Perl.
    """
    folder = Path(__file__).resolve().parents[1] / 'assets' / 'exiftool'
    if os.name == 'nt':
        exe = folder / 'exiftool.exe'
        return [str(exe)] if exe.exists() else None
    script = folder / 'unix' / 'exiftool'
    perl = '/usr/bin/perl' if Path('/usr/bin/perl').exists() else shutil.which('perl')
    return [perl, str(script)] if perl and script.exists() else None


def run_exiftool(command, arguments, timeout=15):
    """Keep photo and temporary paths off the Windows ANSI command line.

    ExifTool reads one UTF-8 argument per line from stdin.  Keep -config first
    on argv, and never let a newline in a path or keyword create an option.
    """
    lines = [str(arg) for arg in arguments]
    if any('\n' in arg or '\r' in arg or '\0' in arg for arg in lines):
        raise ValueError('Invalid line break or NUL in ExifTool argument')
    return subprocess.run([*command, '-config', '', '-charset', 'filename=UTF8', '-@', '-'],
                          input=('\n'.join(lines) + '\n').encode('utf-8'), capture_output=True,
                          timeout=timeout, env=dict(os.environ, LC_ALL='C', LANG='C', LC_CTYPE='C'),
                          creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))


def metadata(path):
    key = _metadata_key(path)
    if key is not None:
        with _metadata_lock:
            if key in _metadata_cache:
                _metadata_cache.move_to_end(key)
                return dict(_metadata_cache[key]), ''
    command = exiftool()
    if command is None:
        return {}, tr('未安装元数据读取器')
    try:
        result = run_exiftool(command, ['-j',
            '-ColorTemperature#', '-WhiteBalance#', '-Make', '-Model', '-LensMake', '-LensModel', '-Lens', '-LensID',
            '-DateTimeOriginal', '-CreateDate', '-FNumber#', '-ExposureTime#', '-ISO#', '-FocalLength#',
            # 1.5.1: lens profile matching (crop factor, focus distance).
            '-FocalLengthIn35mmFormat#', '-ScaleFactor35efl#', '-FocusDistance#', '-FocusDistance2#',
            '-ApproximateFocusDistance#', '-SubjectDistance#',
            # 1.5.2: Nikon "High Efficiency" NEFs are recognised before LibRaw tries them.
            '-NEFCompression#',
            # 2.1.2: the camera's colour space for files without a profile (icc_input.camera_space),
            # and the position the photo was taken at (photo_metadata, the GPS border).
            '-ColorSpace#', '-InteropIndex', '-Composite:GPSLatitude#', '-Composite:GPSLongitude#',
            '-Composite:GPSAltitude#',
            '--', str(Path(path).resolve())])
        if result.returncode:
            return {}, tr('元数据读取失败；使用相机白平衡增益')
        tags = json.loads(result.stdout.decode('utf-8'))[0]
        if key is not None:
            with _metadata_lock:
                _metadata_cache[key] = dict(tags)
                _metadata_cache.move_to_end(key)
                while len(_metadata_cache) > METADATA_CACHE_ITEMS:
                    _metadata_cache.popitem(last=False)
        return tags, ''
    except (OSError, ValueError, IndexError, subprocess.TimeoutExpired):
        return {}, tr('元数据不可用；使用相机白平衡增益')


def from_metadata(tags, estimated=None):
    value = tags.get('ColorTemperature')
    if isinstance(value, (int, float)) and 1500 <= value <= 25000:
        return dict(camera_kelvin=float(value), kelvin=float(value), estimated=False)
    value = estimated if estimated is not None and 1500 <= estimated <= 25000 else None
    return dict(camera_kelvin=value, kelvin=value, estimated=value is not None)


def estimate(raw, matrix=None):
    """Approximate CCT from LibRaw's XYZ-to-camera calibration and as-shot gains.

    ``matrix`` replaces LibRaw's calibration for bodies it has none for (1.5.2).
    This is an estimate, never a substitute for a recorded camera Kelvin tag.
    McCamy's approximation is restricted to its useful photographic interval.
    """
    try:
        gains = np.asarray(raw.camera_whitebalance[:3], dtype=float)
        if np.min(gains) <= 0:
            return None
        xyz = np.linalg.solve(np.asarray(raw.rgb_xyz_matrix[:3] if matrix is None else matrix, dtype=float), 1 / gains)
        if np.min(xyz) <= 0:
            return None
        x, y = (xyz / xyz.sum())[:2]
        if not (.22 < x < .55 and .23 < y < .48):
            return None
        n = (x - .3320) / (.1858 - y)
        t = 449*n**3 + 3525*n**2 + 6823.3*n + 5520.33
        return float(round(t / 10) * 10) if 2500 <= t <= 10000 else None
    except (ValueError, np.linalg.LinAlgError, AttributeError):
        return None


def illuminant_rgb(kelvin):
    # Planckian chromaticity approximation, normalized to a neutral green channel.
    t = float(np.clip(kelvin, 1667, 25000))
    x = (-.2661239e9/t**3 - .2343580e6/t**2 + .8776956e3/t + .179910) if t <= 4000 else (-3.0258469e9/t**3 + 2.1070379e6/t**2 + .2226347e3/t + .240390)
    if t <= 2222:
        y = -1.1063814*x**3 - 1.34811020*x**2 + 2.18555832*x - .20219683
    elif t <= 4000:
        y = -.9549476*x**3 - 1.37418593*x**2 + 2.09137015*x - .16748867
    else:
        y = 3.0817580*x**3 - 5.87338670*x**2 + 3.75112997*x - .37001483
    rgb = np.array([[3.2406,-1.5372,-.4986],[-.9689,1.8758,.0415],[.0557,-.2040,1.0570]]) @ np.array([x/y, 1., (1-x-y)/y])
    rgb = np.maximum(rgb, .025)
    return rgb / rgb[1]


def gains(settings):
    a, b = settings.get('camera_kelvin'), settings.get('kelvin')
    if a is None or b is None or a == b:
        return np.ones(3, np.float32)
    return np.clip(illuminant_rgb(a) / illuminant_rgb(b), .125, 8).astype(np.float32)
