"""Separate timestamped output folders for each GUI download request."""

from pathlib import Path as _Path
import sys as _sys
_PROJECT_ROOT = str(_Path(__file__).resolve().parents[1])
if _PROJECT_ROOT not in _sys.path:
    _sys.path.insert(0, _PROJECT_ROOT)

from datetime import datetime, timedelta
from pathlib import Path


OUTPUT_ROOT = Path(__file__).resolve().parents[1] / 'output_results'


def download_times(start, end, interval_seconds, max_frames):
    """Sample the requested UTC range without silently truncating it."""
    if end < start:
        raise ValueError('End must be on or after start (UTC).')
    if interval_seconds <= 0 or max_frames < 1:
        raise ValueError('Interval and maximum frames must be positive.')
    count = (end - start) // timedelta(seconds=interval_seconds) + 1
    if count > max_frames:
        raise ValueError(f'This range requests {count} frames. Increase Max Frames '
                         'or choose a longer interval.')
    return [start + timedelta(seconds=i * interval_seconds) for i in range(count)]


INTERVAL_SECONDS = {'seconds': 1, 'minutes': 60, 'hours': 3600, 'days': 86400}


def _new_folder(day, base):
    day.mkdir(parents=True, exist_ok=True)
    for suffix in range(10000):
        folder = day / (base + (f'_{suffix}' if suffix else ''))
        try:
            folder.mkdir()
        except FileExistsError:
            continue
        return str(folder)
    raise FileExistsError('Could not allocate a new download output folder')


class DownloadRun:
    # One download click: output_results/<image date UTC>/<source>_<click time>/, one folder per image date
    def __init__(self, source='gcs'):
        self.source = source
        self.stamp = datetime.now().astimezone().strftime('%H-%M-%S_%f')
        self.folders = {}

    def folder_for(self, when):
        key = when.strftime('%Y-%m-%d')
        if key not in self.folders:
            self.folders[key] = _new_folder(OUTPUT_ROOT / key, f'{self.source}_{self.stamp}')
        return self.folders[key]


def create_download_folder(source='gcs', when=None):
    now = datetime.now().astimezone()
    day = OUTPUT_ROOT / (when or now).strftime('%Y-%m-%d')
    return _new_folder(day, f"{source}_{now.strftime('%H-%M-%S_%f')}")
