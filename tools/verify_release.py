"""Offline preflight for the Windows packages. Never logs in, commits or uploads."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lumen import __version__, updates  # noqa: E402

PUBLISH = ROOT / '.publish' / ('v' + __version__.replace('.', ''))
PACKAGES = PUBLISH / 'packages'
BASE = f'LumenRAW-{__version__}-'


def require(ok, what):
    if not ok:
        raise ValueError(what)


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def check(require_signed=False):
    require((PUBLISH / 'logs/status.txt').read_text(encoding='utf-8-sig').strip().startswith(
        'SUCCESS ' + __version__ + ' '), 'Build has not completed successfully')
    for name in ('release-notes.md', 'commit-message.txt'):
        require(__version__ in (PUBLISH / name).read_text(encoding='utf-8-sig'), f'Wrong version in {name}')
    checksums = {}
    for line in (PACKAGES / 'SHA256SUMS.txt').read_text('utf-8-sig').splitlines():
        digest, name = line.split(None, 1)
        require(name not in checksums, f'Duplicate checksum: {name}')
        checksums[name] = digest
    require(set(checksums) == {BASE + suffix for suffix in ('Setup.exe', 'Update.exe', 'Windows.zip')},
            'Expected exactly the setup, update and portable checksums')
    for name, digest in checksums.items():
        require(sha256(PACKAGES / name) == digest, f'Content changed: {name}')

    feed_path = PACKAGES / 'lumen-update.json'
    feed = read(feed_path)
    windows = feed['windows']
    require(feed['version'] == windows['version'] == __version__, 'Stale update feed')
    require(feed['notes'] == read(PUBLISH / 'update-notes.json'), 'Stale update notes')
    for kind in ('setup', 'update'):
        name = BASE + kind.capitalize() + '.exe'
        package = windows[kind]
        url = f'https://github.com/hety0211/lumen-raw/releases/download/v{__version__}/{name}'
        require(package['url'] == url and package['sha256'] == checksums[name]
                and package['bytes'] == (PACKAGES / name).stat().st_size, f'Bad feed entry: {kind}')
        report = read(PACKAGES / (BASE + ('Installer' if kind == 'setup' else 'Update') + '-verified.json'))
        require(report['version'] == __version__ and report['package'] == kind
                and report['installer_files_match_portable'], f'Extraction mismatch: {kind}')
    archive = read(PACKAGES / (BASE + 'Windows.json'))
    require(archive['version'] == __version__ and archive['zip_crc_verified']
            and archive['sha256'] == checksums[BASE + 'Windows.zip'], 'Portable verification failed')
    program = ROOT / 'dist/LumenRAW'
    require(windows['models'] == read(program / '_internal/assets/ai-models.json'), 'Stale model manifest')
    models = windows['models']['models']
    for item in models.values():
        name = item['file']
        require(Path(name).name == name, 'Invalid model file name')
        path = program / 'models' / name
        require(path.stat().st_size == item['bytes'] and sha256(path) == item['sha256'], f'Bad model: {name}')
    for folder in ('source-smoke', 'portable-smoke', 'cli-smoke', 'installer-smoke', 'installer-cli-smoke'):
        require(read(PUBLISH / folder / 'report.json')['ok'], f'Failed smoke test: {folder}')
    require(read(PUBLISH / 'update-smoke/report.json')['update_package_models_ok'], 'Update model test failed')
    signature = PACKAGES / 'lumen-update.json.sig'
    signed = signature.exists()
    if signed:
        require(updates.signed(feed_path.read_bytes(), signature.read_bytes()), 'Invalid release signature')
    elif require_signed:
        raise ValueError('Missing lumen-update.json.sig. Sign with a trusted release key before publishing.')
    return dict(version=__version__, packages=checksums, models=len(models), signed=signed,
                local_checks_passed=True, mode='offline')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--require-signed', action='store_true')
    args = parser.parse_args()
    try:
        report = check(args.require_signed)
    except (OSError, KeyError, ValueError, TypeError) as error:
        raise SystemExit(f'Preflight failed: {error}')
    print(json.dumps(report, indent=2))
    if not report['signed']:
        print('LOCAL TEST ONLY - update feed unsigned. Publication blocked.')
