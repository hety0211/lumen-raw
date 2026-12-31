"""Build the private arm64 LibRaw snapshot used for ARW6 and Nikon HE/HE★."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[2]
REV = 'a8f6488f4403ea3bd8d7ec6b16e904b2e82b89b3'
SHA = '933f2987cf8167ee60ff802fc6e98901a27eca47baa2d6611cd7099dc3680a5f'
BRIDGE = Path(__file__).with_name('lumen_bridge.cpp')
OUTPUT = ROOT / 'assets/raw23/liblumen_raw23.dylib'


def digest(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def archive(work):
    local = os.environ.get('LUMEN_RAW23_ARCHIVE')
    path = Path(local) if local else ROOT / '.asset-cache' / f'LibRaw-{REV}.zip'
    if not local and not path.exists():
        url = f'https://codeload.github.com/LibRaw/LibRaw/zip/{REV}'
        with urllib.request.urlopen(url, timeout=60) as src, (work/'source.zip').open('wb') as out:
            shutil.copyfileobj(src, out)
        if digest(work/'source.zip') != SHA:
            raise ValueError('Unexpected LibRaw source archive')
        path.parent.mkdir(exist_ok=True)
        (work/'source.zip').replace(path)
    if digest(path) != SHA:
        raise ValueError('LibRaw archive checksum mismatch')
    with zipfile.ZipFile(path) as z:
        z.extractall(work)
    return work / f'LibRaw-{REV}'


def sources(tree):
    # Use the exact set of translation units in the Windows build of this snapshot.
    manifest = (tree/'Makefile.mingw').read_text().split('LR_INCLUDES=')[0]
    targets = re.findall(r'object/(\w+)\.o', manifest)
    if not {'sony_arw6', 'nikonhe'} <= set(targets):
        raise ValueError('Missing LibRaw decoders')
    cpp = {p.stem:p for p in (tree/'src').rglob('*.cpp')}
    return [cpp[t] for t in targets] + [BRIDGE]


def main():
    if sys.platform != 'darwin' or platform.machine() != 'arm64':
        raise SystemExit('Build on an Apple silicon Mac.')
    compiler = subprocess.check_output(['xcrun', '--find', 'clang++'], text=True).strip()
    sdk = subprocess.check_output(['xcrun', '--sdk', 'macosx', '--show-sdk-path'], text=True).strip()
    version = subprocess.check_output([compiler, '--version']) + sdk.encode()
    build = ROOT / 'build' / 'raw23'
    build.mkdir(parents=True, exist_ok=True)
    state = build / 'stamp'
    key = hashlib.sha256(version + SHA.encode() + BRIDGE.read_bytes() + Path(__file__).read_bytes()).hexdigest()
    if OUTPUT.is_file() and state.is_file() and state.read_text() == key+digest(OUTPUT):
        print('LibRaw bridge up to date.')
        return
    with tempfile.TemporaryDirectory(dir=build) as tmp:
        work = Path(tmp)
        tree = archive(work)
        flags = [compiler, '-isysroot', sdk, '-arch', 'arm64', '-mmacosx-version-min=15.0']
        def compile_cpp(path):
            obj = work / (path.stem + '.o')
            subprocess.run(flags + ['-std=c++17', '-O3', '-fPIC', '-fno-strict-aliasing',
                           '-fvisibility=hidden', '-DLIBRAW_BUILDLIB', '-I', tree,
                           '-c', path, '-o', obj], check=True)
            return obj
        with ThreadPoolExecutor(max_workers=min(6, os.cpu_count() or 2)) as pool:
            objects = list(pool.map(compile_cpp, sources(tree)))
        lib = work / OUTPUT.name
        subprocess.run(flags + ['-dynamiclib', '-Wl,-install_name,@rpath/'+lib.name,
                                *objects, '-o', lib], check=True)
        subprocess.run(['codesign', '--force', '--sign', '-', '--timestamp=none', lib], check=True)
        subprocess.run(['codesign', '--verify', '--strict', lib], check=True)
        subprocess.run(['otool', '-L', lib], check=True)
        lib.replace(OUTPUT)
        state.write_text(key + digest(OUTPUT))
        print('Built', OUTPUT, digest(OUTPUT))


if __name__ == '__main__':
    main()
