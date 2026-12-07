
from pathlib import Path as _Path
import sys as _sys
_PROJECT_ROOT = str(_Path(__file__).resolve().parents[1])
if _PROJECT_ROOT not in _sys.path:
    _sys.path.insert(0, _PROJECT_ROOT)

import argparse
import json
import os
import sys
import time
import traceback
from datetime import datetime, timedelta

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, ROOT)

from cme import temporal_input as ti
from cme.cme_operations import EventTracker, _hazard_rank, event_reportable, event_summary, process_frame

MAX_BACKLOG = timedelta(days=4)   # Helioviewer C2 typically lags hours, at times ~3 days
FIRST_RUN_LOOKBACK = timedelta(hours=6)
ACTIVE_CADENCE = timedelta(minutes=12)   # LASCO C2 native cadence
STALE_HOURS = 24                         # status.json data_stale when the newest C2 frame is older
MIN_EVENT_FRAMES = 2                     # an event needs this many frames to be catalogued/alerted


def _atomic_json(path, obj):
    tmp = path + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(obj, f, indent=1, default=str)
    os.replace(tmp, path)


class CMEMonitor:
    def __init__(self, out_dir='data/operations', catalog_json='data/cme_events_catalog.json',
                 state_file='last_run.json', cadence_min=30, pipeline=None):
        from cme.cme_pipeline import CMEAutomationPipeline
        self.out_dir = out_dir
        self.frames_dir = os.path.join(out_dir, 'frames')
        os.makedirs(self.frames_dir, exist_ok=True)
        self.catalog_json = catalog_json
        self.catalog_xlsx = os.path.splitext(catalog_json)[0] + '.xlsx'
        self.state_file = state_file
        self.cadence = timedelta(minutes=cadence_min)
        self.pipeline = pipeline or CMEAutomationPipeline(enable_gcs=True)
        state = {}
        if os.path.exists(state_file):
            try:
                state = json.load(open(state_file, encoding='utf-8'))
            except Exception as exc:
                print(f'[warn] unreadable {state_file}: {exc}')
        lt = state.get('last_c2_time')
        self.last_c2 = datetime.fromisoformat(lt) if lt and 'T' in lt and len(lt) <= 19 else None
        self.seen_ids = list(state.get('seen_c2_ids', []))
        self.alerted = set(state.get('alerted', []))
        self.tracker = EventTracker(state.get('tracker'))
        self.events = {e['event_id']: e for e in state.get('closed_events', [])}
        for e in self.tracker.open:
            self.events[e['event_id']] = e
        self.status = {'frames_processed': 0, 'frames_skipped': 0, 'last_error': None}

    # ---- persistence -------------------------------------------------------------------
    def _write_outputs(self):
        # Single-frame detections (fragments of a passing CME, streamer flickers) are not reported;
        # a Full Halo is reported at once.
        rows = [event_summary(e) for e in sorted(self.events.values(), key=lambda e: e['first_seen'])
                if event_reportable(e, MIN_EVENT_FRAMES)]
        other = []
        if os.path.exists(self.catalog_json):
            try:
                other = [r for r in json.load(open(self.catalog_json, encoding='utf-8'))
                         if isinstance(r, dict) and r.get('source') != 'operations']
            except Exception:
                other = []
        _atomic_json(self.catalog_json, other + rows)
        try:
            import pandas as pd
            pd.DataFrame(rows).to_excel(self.catalog_xlsx + '.tmp.xlsx', index=False)
            os.replace(self.catalog_xlsx + '.tmp.xlsx', self.catalog_xlsx)
        except Exception as exc:
            print(f'[warn] Excel catalogue not written: {exc}')
        with open(os.path.join(self.out_dir, 'alerts.jsonl'), 'a', encoding='utf-8') as f:
            for r in rows:
                if r['event_id'] not in self.alerted and (r['is_halo'] or _hazard_rank(r['earth_hazard_level']) >= 2):
                    f.write(json.dumps(dict(r, alert_time_utc=datetime.utcnow().isoformat(timespec='seconds')),
                                       default=str) + '\n')
                    self.alerted.add(r['event_id'])
                    print(f"[ALERT] {r['event_id']} PA {r['central_pa_deg']} AW {r['angular_width_deg']} "
                          f"halo={r['is_halo']} hazard={r['earth_hazard_level']}", flush=True)

    def _write_state(self):
        closed = [e for e in self.events.values() if e.get('status') == 'closed']
        _atomic_json(self.state_file, {
            'last_c2_time': self.last_c2.isoformat() if self.last_c2 else None,
            'seen_c2_ids': self.seen_ids[-200:], 'alerted': sorted(self.alerted),
            'tracker': self.tracker.to_state(), 'closed_events': closed[-2000:]})

    def _write_status(self, **extra):
        self.status.update(extra, updated_utc=datetime.utcnow().isoformat(timespec='seconds'),
                           last_c2_processed=self.last_c2.isoformat() if self.last_c2 else None,
                           open_events=len(self.tracker.open), events_total=len(self.events))
        _atomic_json(os.path.join(self.out_dir, 'status.json'), self.status)

    # ---- processing --------------------------------------------------------------------
    @staticmethod
    def _next_request(t, last_request, stop):
        # The frame at the window end is always requested once, even when the cadence steps past it
        # (otherwise a resumed run could stop one frame short of an uninterrupted one).
        return stop if (t > stop and last_request is not None and last_request < stop) else t

    def process_window(self, start, stop):
        t = start
        last_request = None
        while t <= stop:
            last_request = t
            try:
                rec, why = process_frame(self.pipeline, t, self.frames_dir, set(self.seen_ids))
            except Exception as exc:
                rec, why = None, f'error: {exc}'
                self.status['last_error'] = f'{t}: {exc}'
            if rec is None or (self.last_c2 and datetime.fromisoformat(rec['lasco_time'].replace(' ', 'T')) <= self.last_c2):
                self.status['frames_skipped'] += 1
                if why and not why.startswith('C2 frame already'):
                    print(f'[skip] {t:%Y-%m-%d %H:%M} {why}', flush=True)
                t = self._next_request(t + (ACTIVE_CADENCE if self.tracker.open else self.cadence), last_request, stop)
                continue
            for e in self.tracker.update(rec):
                self.events[e['event_id']] = e
            for e in self.tracker.open:
                self.events[e['event_id']] = e
            with open(os.path.join(self.out_dir, 'frames.jsonl'), 'a', encoding='utf-8') as f:
                f.write(json.dumps(rec, default=str) + '\n')
            self.last_c2 = datetime.fromisoformat(rec['lasco_time'].replace(' ', 'T'))
            self.seen_ids.append(rec['lasco_id'])
            self.status['frames_processed'] += 1
            self._write_outputs()          # outputs first ...
            self._write_state()            # ... then the state that marks them done
            cl = ', '.join(f"PA {c['pa']} AW {c['aw']}" for c in rec['clusters']) or '-'
            print(f"[{rec['lasco_time']}] {'STEREO+LASCO' if rec['stereo_available'] else 'LASCO only  '} "
                  f"{'gap60' if rec['long_gap_fallback'] else 'gap12'} "
                  f"CMEs: {cl} | hazard {rec['gcs'].get('hazard_level')}", flush=True)
            # Adaptive cadence: every C2 frame (~12 min) while a CME is in the field, for tracking
            # and leading-edge speed; --cadence otherwise.
            step = ACTIVE_CADENCE if self.tracker.open else self.cadence
            t = self._next_request(max(t + step, self.last_c2 + timedelta(minutes=1)), last_request, stop)
        self._write_status()

    def run_cycle(self):
        now = datetime.utcnow()
        try:
            _, latest = ti.closest_image(ti.SOURCE_C2, now)
        except Exception as exc:
            self._write_status(last_error=f'Helioviewer query failed: {exc}',
                               source_available=False, data_stale=True)
            print(f'[error] Helioviewer query failed: {exc}')
            return
        start = self.last_c2 + timedelta(minutes=1) if self.last_c2 else latest - FIRST_RUN_LOOKBACK
        self.status.update(source_available=True, last_error=None)
        start = max(start, latest - MAX_BACKLOG)
        print(f'[cycle] {now:%Y-%m-%d %H:%M} UTC | latest C2 on Helioviewer {latest} '
              f'(lag {(now - latest).total_seconds() / 3600:.1f} h) | processing {start:%m-%d %H:%M} -> {latest:%m-%d %H:%M}',
              flush=True)
        self.status['data_latency_hours'] = round((now - latest).total_seconds() / 3600, 1)
        # Helioviewer C2 normally lags hours; days without new C2 frames mean the feed has stalled
        # and "no CME" in the catalogue says nothing about the Sun now.
        self.status['data_stale'] = self.status['data_latency_hours'] > STALE_HOURS
        if self.status['data_stale']:
            print(f"[warn] Helioviewer C2 data are {self.status['data_latency_hours']:.0f} h old (> {STALE_HOURS} h)", flush=True)
        self.status['latest_c2_available'] = latest.isoformat()
        if start <= latest:
            self.process_window(start, latest)
        else:
            self._write_status()


def main():
    ap = argparse.ArgumentParser(description='Headless CME monitoring daemon')
    ap.add_argument('--once', action='store_true', help='run one cycle and exit')
    ap.add_argument('--poll-min', type=int, default=60, help='minutes between cycles')
    ap.add_argument('--cadence', type=int, default=30, help='minutes between processed C2 frames')
    ap.add_argument('--replay', nargs=2, metavar=('START', 'STOP'), help='process a past window (ISO times)')
    ap.add_argument('--out', default=None, help='output folder (replay: separate catalogue and state)')
    args = ap.parse_args()
    if args.replay:
        out = args.out or f"data/operations_replay/{args.replay[0][:10].replace('-', '')}"
        os.makedirs(out, exist_ok=True)
        mon = CMEMonitor(out_dir=out, catalog_json=os.path.join(out, 'cme_events_catalog.json'),
                         state_file=os.path.join(out, 'last_run.json'), cadence_min=args.cadence)
        start, stop = (datetime.fromisoformat(x) for x in args.replay)
        if mon.last_c2:
            start = max(start, mon.last_c2 + timedelta(minutes=1))
        mon.process_window(start, stop)
        for e in mon.tracker.close_all():
            mon.events[e['event_id']] = e
        mon._write_outputs()
        mon._write_state()
        mon._write_status()
        return
    from cme.cme_runtime import ProcessLock
    writer_lock = ProcessLock(os.path.join(ROOT, 'data', 'operations', 'collector.lock'))
    if not writer_lock.acquire():
        print('CME collector is already running; this invocation will exit.', flush=True)
        return
    # Retain the lock for the entire process lifetime, including --once cycles.
    out = args.out or 'data/operations'
    mon = CMEMonitor(out_dir=out, cadence_min=args.cadence)
    while True:
        try:
            mon.run_cycle()
        except Exception as exc:
            traceback.print_exc()
            mon._write_status(last_error=str(exc))
        if args.once:
            break
        time.sleep(args.poll_min * 60)


if __name__ == '__main__':
    main()
