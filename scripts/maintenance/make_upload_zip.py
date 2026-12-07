"""Create a small runtime-only archive for uploading or copying this project."""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[2]
PACKAGES = ('cme', 'gcs', 'trainmodel', 'scripts', 'web')
ROOT_FILES = (
    'gui.bat', 'tracker.bat', 'gcs.bat', 'setup_env.bat', 'requirements.txt',
    'README.md', 'daily_retrain_audit.json',
)
PRODUCTION_MODELS = (
    'cme_unet_best.pth', 'cme_unet_halo_v2.pth', 'cme_unet_stereo_panel.pth',
    'cme_unet_limb_longgap.pth', 'cme_unet_stereo_beacon.pth',
)
CALIBRATION_FILES = (
    'data/soho_c2/calibration.npz',
    'data/stereo_beacon_fits/calibration.npz',
    'data/stereo_beacon_fits/calibration_v2.npz',
)
BUNDLE_GUIDE = '''CME runtime bundle

Included: current CME/GCS/Tracker source, launchers, dependencies, five production
models, and runtime calibration files.

Excluded: training and benchmark datasets, caches, old checkpoints, reports,
notebooks, temporary output, operational state and machine-specific environments.

Windows setup:
1. Extract this ZIP to a folder with enough free space.
2. Install Python 3.10, 3.11 or 3.12 (64-bit) and add Python to PATH.
3. Double-click setup_env.bat and wait for “Setup finished”. This downloads the
   required Python packages; PyTorch may require several gigabytes temporarily.
4. Double-click gui.bat for date-range CME analysis, tracker.bat for the tracker,
   or gcs.bat for the GCS viewer.

The first run needs internet access. The collector starts from a fresh state and
will gradually build its event catalogue. The original research/data folder is
not part of this runtime ZIP.
'''


def selected_files():
    paths = set(ROOT_FILES)
    for package in PACKAGES:
        folder = ROOT / package
        if not folder.is_dir():
            raise FileNotFoundError(f'Required runtime folder is missing: {package}/')
        for path in folder.rglob('*'):
            if (not path.is_file() or '__pycache__' in path.parts
                    or path.suffix in ('.pyc', '.pyo', '.log')
                    or path.is_relative_to(ROOT / 'scripts' / 'maintenance')):
                continue
            paths.add(path.relative_to(ROOT).as_posix())
    for relative in tuple(f'model/{name}' for name in PRODUCTION_MODELS) + CALIBRATION_FILES:
        paths.add(relative)
    missing = sorted(relative for relative in paths if not (ROOT / relative).is_file())
    if missing:
        raise FileNotFoundError('Missing required bundle files:\n' + '\n'.join(missing))
    return sorted(paths)


def write_bundle(destination):
    destination = Path(destination).resolve()
    if destination == ROOT or ROOT in destination.parents:
        pass
    else:
        raise ValueError('Bundle output must be inside the project workspace.')
    files = selected_files()
    manifest = {
        'created_utc': datetime.utcnow().isoformat(timespec='seconds'),
        'bundle_type': 'runtime_only',
        'source_root': str(ROOT),
        'included_files': len(files) + 2,
        'included_paths': files + ['UPLOAD_README.txt', 'bundle_manifest.json'],
        'excluded': ['data/train', 'data/valid', 'data/test', 'data/halo_dataset',
                     'data/temporal_v1', 'data/operations', 'data/*cache*',
                     'model/backup', 'reports', 'notebooks', '.venv', '__pycache__'],
        'files': [],
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(destination, 'w', compression=zipfile.ZIP_STORED, allowZip64=True) as archive:
        for index, relative in enumerate(files, start=1):
            path = ROOT / relative
            digest = hashlib.sha256()
            with path.open('rb') as source, archive.open(relative, 'w', force_zip64=True) as target:
                while block := source.read(8 * 1024 * 1024):
                    target.write(block)
                    digest.update(block)
            manifest['files'].append({'path': relative, 'size_bytes': path.stat().st_size,
                                      'sha256': digest.hexdigest()})
            if index % 25 == 0 or index == len(files):
                print(f'Added {index}/{len(files)} files', flush=True)
        archive.writestr('UPLOAD_README.txt', BUNDLE_GUIDE)
        archive.writestr('bundle_manifest.json', json.dumps(manifest, ensure_ascii=False, indent=2))
    with zipfile.ZipFile(destination, 'r') as archive:
        bad_member = archive.testzip()
        if bad_member:
            raise zipfile.BadZipFile(f'CRC check failed: {bad_member}')
    print(f'ZIP verified: {destination} ({destination.stat().st_size / 1024**3:.2f} GiB)')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', default=str(ROOT / 'CME_runtime_upload.zip'))
    args = parser.parse_args()
    write_bundle(args.output)


if __name__ == '__main__':
    main()
