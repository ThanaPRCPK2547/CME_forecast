"""Start an independent collector and a window-owned GUI or tracker session."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from cme.cme_runtime import ProcessLock, own_session_children


def production_env():
    env = os.environ.copy()
    for key in ('QT_QPA_PLATFORM', 'CME_LIMB_MODEL_PATH', 'CME_HALO_MODEL_PATH', 'CME_STEREO_MODEL_PATH'):
        env.pop(key, None)
    env.update(PYTHONIOENCODING='utf-8', CME_TEMPORAL='1')
    return env


def ensure_collector(env):
    lock = ProcessLock(ROOT / 'data/operations/collector.lock')
    if not lock.acquire():
        print('Collector already running; reusing it.', flush=True)
        return
    lock.close()
    # The scheduled-task daemon.log may be UTF-16 (PowerShell redirection).
    # Keep this UTF-8 stream separate rather than mixing encodings in that file.
    log_path = ROOT / 'data/operations/collector.log'
    log_path.parent.mkdir(parents=True, exist_ok=True)
    flags = (subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP) if os.name == 'nt' else 0
    with log_path.open('ab', buffering=0) as log:
        child = subprocess.Popen([sys.executable, '-u', str(ROOT / 'cme' / 'cme_background_service.py')],
                                 cwd=ROOT, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                                 creationflags=flags, start_new_session=os.name != 'nt')
    print(f'Starting background collector (PID {child.pid}); log: {log_path}', flush=True)
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        probe = ProcessLock(ROOT / 'data/operations/collector.lock')
        if not probe.acquire():
            print('Collector process confirmed. Network/data availability is recorded in collector.log.', flush=True)
            return
        probe.close()
        if child.poll() is not None:
            raise RuntimeError(f'Collector exited during startup (code {child.returncode}). See {log_path}')
        time.sleep(0.25)
    raise RuntimeError(f'Collector did not acquire its writer lock within 60 seconds. See {log_path}')


def find_browser():
    for command in ('msedge', 'chrome'):
        if found := shutil.which(command):
            return found
    for base in ('PROGRAMFILES(X86)', 'PROGRAMFILES', 'LOCALAPPDATA'):
        for suffix in ('Microsoft/Edge/Application/msedge.exe', 'Google/Chrome/Application/chrome.exe'):
            candidate = Path(os.environ.get(base, '')) / suffix
            if candidate.is_file():
                return str(candidate)
    raise RuntimeError('Microsoft Edge or Google Chrome is required for tracker.bat.')


def run_tracker(env, browser):
    # A separate port/profile makes this session independent of existing browsers/servers.
    server = subprocess.Popen([sys.executable, '-u', str(ROOT / 'cme' / 'gistda_web_server.py'),
                               '--viewer-only', '--port', '8766'], cwd=ROOT, env=env)
    window = None
    try:
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            if server.poll() is not None:
                raise RuntimeError('Tracker server could not start; check whether port 8766 is in use.')
            try:
                with urlopen('http://127.0.0.1:8766/api/status', timeout=1) as response:
                    if response.status == 200:
                        break
            except OSError:
                time.sleep(0.25)
        else:
            raise RuntimeError('Tracker server startup timed out.')
        window = subprocess.Popen([browser, '--app=http://127.0.0.1:8766/',
                                   f'--user-data-dir={ROOT / "data/runtime/tracker_browser"}',
                                   '--disable-background-mode', '--no-first-run', '--no-default-browser-check'],
                                  cwd=ROOT, env=env)
        return window.wait()
    finally:
        if window and window.poll() is None:
            window.terminate()
            window.wait(timeout=10)
        if server.poll() is None:
            server.terminate()
            server.wait(timeout=10)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=('gui', 'tracker'))
    args = parser.parse_args()
    os.chdir(ROOT)
    session_lock = ProcessLock(ROOT / f'data/runtime/{args.mode}.lock')
    if not session_lock.acquire():
        print(f'{args.mode} is already open.', flush=True)
        return 0
    browser = find_browser() if args.mode == 'tracker' else None
    env = production_env()
    ensure_collector(env)  # Must remain OUTSIDE the window-owned job.
    job = own_session_children()  # Retained until process exit; never close while parent is alive.
    print('Close this window to stop this session. Data collection continues independently.', flush=True)
    try:
        if args.mode == 'tracker':
            return run_tracker(env, browser)
        return subprocess.call([sys.executable, str(ROOT / 'cme' / 'main_cme_gui.py'), '--select-range'], cwd=ROOT, env=env)
    finally:
        session_lock.close()


if __name__ == '__main__':
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
    except Exception as exc:
        print(f'Launcher error: {exc}', file=sys.stderr, flush=True)
        sys.exit(1)
