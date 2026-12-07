
from pathlib import Path as _Path
import sys as _sys
_PROJECT_ROOT = str(_Path(__file__).resolve().parents[1])
if _PROJECT_ROOT not in _sys.path:
    _sys.path.insert(0, _PROJECT_ROOT)

#!/usr/bin/env python3

import sys
import os
import re
import math
import time
import json
from datetime import datetime
from typing import List, Dict, Any

import numpy as np
from pathlib import Path
import cv2

import matplotlib
matplotlib.use('Qt5Agg')
matplotlib.rcParams['font.family'] = ['Tahoma', 'Leelawadee UI', 'DejaVu Sans']
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas, \
    NavigationToolbar2QT as NavigationToolbar
from matplotlib.figure import Figure
from matplotlib.gridspec import GridSpec
import matplotlib.patches as patches

from PyQt5 import QtCore, QtWidgets, QtGui
from PyQt5.QtWidgets import (
    QLabel, QCheckBox, QPushButton,
    QTableWidget, QTableWidgetItem, QHeaderView,
    QProgressBar, QGroupBox, QSlider, QDoubleSpinBox
)

# Ensure workspace root is in sys.path
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)
os.chdir(ROOT_DIR)

from cme.download_output import create_download_folder, download_times, INTERVAL_SECONDS, DownloadRun
from gcs.gcs_model import GCSModel
from gcs.gcs_automation import GCSAutomation
from cme.cme_pipeline import CMEAutomationPipeline, MODEL_HALO_PATH, MODEL_LIMB_PATH, MIN_GCS_EVIDENCE_PX
from cme.cme_operations import lasco_clusters, _fallback_pipeline
from cme.cme_parameters import extract_timestamp_from_filename, get_instrument_scales, split_to_512_panels

# Benchmark test cases (one frame per historic event)
# Full-frame benchmark (scripts/mining/build_fullframe.py) is preferred: the
# data/test_unique screenshots are imageScale=15 crops that hide most of the CME.
# CME_BENCHMARK_DIR overrides the folder.
UNIQUE_DIR = os.environ.get("CME_BENCHMARK_DIR") or next(
    (d for d in (os.path.join(ROOT_DIR, "data", "test_fullframe_temporal"), os.path.join(ROOT_DIR, "data", "test_fullframe"),
                 os.path.join(ROOT_DIR, "data", "test_unique"))
     if os.path.isdir(d)), os.path.join(ROOT_DIR, "data", "test_unique"))
BENCHMARK_EVENTS = []

# Temporal composites (temporal_input.build_input: [current, running diff, previous]) are shown
# as the current frame only; the model still receives all three channels.
TEMPORAL_DISPLAY = os.environ.get("CME_TEMPORAL", "1") == "1"  # ch0 of a grayscale frame is the frame itself


def _display_rgb(rgb):
    if TEMPORAL_DISPLAY and rgb.ndim == 3:
        return np.dstack([rgb[..., 0]] * 3)
    return rgb


# Expected Limb/Halo routing from the CDAW catalog (scripts/mining/label_from_cdaw.py),
# which replaces the unreliable filename labels when present.
_EXPECTED = {}
try:
    import json as _json
    with open(os.path.join(UNIQUE_DIR, "expected_modes.json"), "r", encoding="utf-8") as _f:
        _EXPECTED = _json.load(_f).get("frames", {})
except (OSError, ValueError):
    _EXPECTED = {}

if os.path.exists(UNIQUE_DIR):
    import glob
    _unique_files = sorted(glob.glob(os.path.join(UNIQUE_DIR, "*.jpg")) +
                           [f for f in glob.glob(os.path.join(UNIQUE_DIR, "*.png")) if not f.endswith("_mask.png")])
    for i, p in enumerate(_unique_files, 1):
        fname = os.path.basename(p)
        is_halo = 'halo' in fname.lower()
        is_quiet = 'quiet' in fname.lower()
        raw_name = re.sub(r'_stereo-.*$', '', fname.replace('cme_unique_', ''))

        if is_quiet:
            mode = 'QuietSun'
            hazard = 'None'
            clean_title = 'Quiet Sun Baseline (Zero-CME Negative Control)'
            desc = 'Rule 0: Verify zero false-positive CME detection on quiet solar background.'
        elif is_halo:
            mode = 'Halo'
            hazard = 'Moderate/High'
            clean_title = raw_name.replace('_', ' ')
            desc = 'Rule 1 & 12: Full Halo CME wide-angle shock front detection and Earth-hazard escalation.'
        else:
            mode = 'Limb'
            hazard = 'None'
            clean_title = raw_name.replace('_', ' ')
            desc = 'Rule 1 & 7: Directional Limb CME protection and non-Earth-directed trajectory.'

        expect_cme = False
        if fname in _EXPECTED:
            mode = _EXPECTED[fname]['expected_mode']  # 'Halo' | 'NotHalo' | 'Any'
            expect_cme = bool(_EXPECTED[fname].get('expect_cme', False))
            desc = _EXPECTED[fname].get('desc') or f"CDAW-derived routing: {mode} (filename said {_EXPECTED[fname]['filename_label']})."
        BENCHMARK_EVENTS.append({
            'id': f'CME-{i:02d}',
            'title': clean_title,
            'path': p.replace('\\', '/'),
            'expected_mode': mode,
            'expected_hazard': hazard,
            'expect_cme': expect_cme,
            'expected_pa': _EXPECTED.get(fname, {}).get('cpa', _EXPECTED.get(fname, {}).get('cdaw_cpa')),
            'desc': desc
        })
else:
    # Fallback to local files
    BENCHMARK_EVENTS = [
        {
            'id': 'TEST-1',
            'title': 'Limb CME 2014-07-22 (NW Limb)',
            'path': 'data/test/cme_unique_20140722_185400_2014_07_22_NW_Limb_CME_stereo-COR2A_lasco-C2.jpg',
            'expected_mode': 'Limb',
            'expected_hazard': 'None',
            'desc': 'Verify Limb CME unconstrained parameters.'
        }
    ]
# =====================================================================
# 1. ReadOnlySliderBox widget (read-only version of gcs_gui's SliderAndTextbox)
# =====================================================================
class WrapLabel(QLabel):
    # Wraps long paths and file names inside the fixed-width side panel instead of widening it
    def __init__(self, text=''):
        super().__init__()
        self.setWordWrap(True)
        self.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)
        self.setText(text)

    def setText(self, text):
        for ch in (chr(92), '/', '_'):
            text = str(text).replace(ch, ch + ZWSP)
        super().setText(text)


ZWSP = chr(0x200b)


class ReadOnlySliderBox(QtWidgets.QWidget):
    def __init__(self, label: str, min_val: float, max_val: float, init_val: float, resolution: float = 0.01):
        super().__init__()
        self.resolution = resolution

        self.label = QLabel(label)
        self.label.setStyleSheet("font-weight: bold; color: #111111; font-size: 11px;")

        self.slider = QSlider(QtCore.Qt.Horizontal)
        self.slider.setMinimum(int(round(min_val / resolution)))
        self.slider.setMaximum(int(round(max_val / resolution)))
        self.slider.setValue(int(round(init_val / resolution)))
        self.slider.setEnabled(False)  # Read-only
        self.slider.setStyleSheet("""
            QSlider::groove:horizontal {
                border: 1px solid #94a3b8;
                height: 6px;
                background: #e2e8f0;
                border-radius: 3px;
            }
            QSlider::sub-page:horizontal {
                background: #0284c7;
                border-radius: 3px;
            }
            QSlider::handle:horizontal {
                background: #008891;
                border: 1px solid #005f63;
                width: 14px;
                margin-top: -4px;
                margin-bottom: -4px;
                border-radius: 7px;
            }
        """)

        self.numbox = QDoubleSpinBox()
        self.numbox.setLocale(QtCore.QLocale.c())
        self.numbox.setMinimum(min_val)
        self.numbox.setMaximum(max_val)
        self.numbox.setValue(init_val)
        dec = -int(math.floor(math.log10(resolution))) if resolution < 1.0 else 0
        self.numbox.setDecimals(max(0, dec))
        self.numbox.setSingleStep(resolution)
        self.numbox.setReadOnly(True)
        self.numbox.setButtonSymbols(QtWidgets.QAbstractSpinBox.NoButtons)
        self.numbox.setStyleSheet("""
            QDoubleSpinBox {
                color: #0f172a;
                background-color: #f1f5f9;
                border: 1px solid #cbd5e1;
                border-radius: 4px;
                padding: 2px 6px;
                font-weight: bold;
                font-size: 11px;
            }
        """)

        vlayout = QtWidgets.QVBoxLayout(self)
        vlayout.setContentsMargins(0, 2, 0, 2)
        vlayout.setSpacing(2)

        hlayout = QtWidgets.QHBoxLayout()
        hlayout.setContentsMargins(0, 0, 0, 0)
        hlayout.addWidget(self.slider, stretch=3)
        hlayout.addWidget(self.numbox, stretch=1)

        vlayout.addWidget(self.label)
        vlayout.addLayout(hlayout)

    @QtCore.pyqtSlot(float)
    def setValue(self, val: float):
        self.numbox.setValue(val)
        self.slider.setValue(int(round(val / self.resolution)))

    @property
    def val(self) -> float:
        return self.numbox.value()


# =====================================================================
# 2. Automated Test Worker Thread
# =====================================================================
class AutoTestWorker(QtCore.QThread):
    sig_error = QtCore.pyqtSignal(str)
    sig_test_started = QtCore.pyqtSignal(int, dict)
    sig_frame_processed = QtCore.pyqtSignal(int, dict, dict)
    sig_test_finished = QtCore.pyqtSignal(int, dict, bool, float)
    sig_all_finished = QtCore.pyqtSignal(bool, int, int, float)

    def __init__(self, benchmark_events: List[Dict[str, Any]], delay_sec: float = 1.5, parent=None):
        super().__init__(parent)
        self.events = benchmark_events
        self.delay_sec = delay_sec
        self.is_paused = False
        self.is_stopped = False
        self._mutex = QtCore.QMutex()
        self._cond = QtCore.QWaitCondition()

        # Initialize pipeline once
        self.pipeline = None

    def pause(self):
        self._mutex.lock()
        self.is_paused = True
        self._mutex.unlock()

    def resume(self):
        self._mutex.lock()
        self.is_paused = False
        self._cond.wakeAll()
        self._mutex.unlock()

    def stop(self):
        self._mutex.lock()
        self.is_stopped = True
        self.is_paused = False
        self._cond.wakeAll()
        self._mutex.unlock()

    def set_delay(self, delay: float):
        self.delay_sec = max(0.1, delay)

    def run(self):
        total_start = time.time()
        try:
            self.pipeline = CMEAutomationPipeline(enable_gcs=True)
        except Exception as exc:
            self.sig_error.emit(f'Cannot load models: {exc}')
            self.sig_all_finished.emit(False, 0, len(self.events), time.time() - total_start)
            return
        passed_count = 0
        failed_count = 0

        for idx, event in enumerate(self.events):
            self._mutex.lock()
            if self.is_stopped:
                self._mutex.unlock()
                break
            while self.is_paused:
                self._cond.wait(self._mutex)
                if self.is_stopped:
                    break
            self._mutex.unlock()

            if self.is_stopped:
                break

            self.sig_test_started.emit(idx, event)
            t_start = time.time()

            img_path = event['path']
            if not os.path.exists(img_path):
                failed_count += 1
                self.sig_test_finished.emit(idx, event, False, 0.0)
                continue

            try:
                # 1. Process image through dual-expert pipeline
                # '_gap60_' composites are the daemon's long-gap fallback input: run exactly as in
                # cme_operations.process_frame (long-gap model cme_unet_limb_longgap.pth, no Halo)
                gap60 = '_gap60_' in os.path.basename(img_path)
                pipe = _fallback_pipeline(self.pipeline) if gap60 else self.pipeline
                out = pipe.process_image(img_path, save_overlay=False, return_visuals=True, allow_halo=not gap60)
                res = out['params']
                res['pred_mask'] = out['mask']  # the plain params dict has no mask, so the overlay never drew
                res['fit_mask'] = out.get('gcs_mask', out['mask'])

                # 2. Get GCS mesh points directly from fitted parameters
                gcs_temp = GCSModel(
                    lon=res.get('gcs_lon', 0.0),
                    lat=res.get('gcs_lat', 0.0),
                    tilt=res.get('gcs_tilt', 0.0),
                    half_angle=res.get('gcs_half_angle', 25.0),
                    aspect_ratio=res.get('gcs_aspect_ratio', 0.28),
                    height=res.get('gcs_height', 6.0)
                )
                rings_3d, spine_3d = gcs_temp.generate_mesh()
                res['rings_3d'] = rings_3d
                res['spine_3d'] = spine_3d

                # 3. Determine test invariant verdict
                event.pop('verdict_note', None)
                event.pop('verdict', None)
                is_halo_detected = res.get('gcs_is_halo_mode', False)
                lasco_mask = np.isin(res['pred_mask'][:, res['pred_mask'].shape[1] // 2:], [1, 2])
                clusters = lasco_clusters(cv2.resize(lasco_mask.astype(np.uint8), (512, 512),
                                                    interpolation=cv2.INTER_NEAREST).astype(bool))
                if event['expected_mode'] == 'QuietSun':
                    # Negative control: no massive CME hallucination
                    success = not clusters
                elif event['expected_mode'] == 'Limb':
                    success = (not is_halo_detected) or (res.get('gcs_half_angle', 0) <= 55.0)
                elif event['expected_mode'] == 'Any':
                    # Downloaded frames have no expected answer: report whether a CME is present.
                    success = True
                    event['verdict'] = 'CME FOUND' if clusters else 'nan'
                    if not clusters:
                        event['verdict_note'] = f"No CME in this frame (no LASCO cluster reaches {MIN_GCS_EVIDENCE_PX} px)"
                elif event['expected_mode'] == 'NotHalo':
                    success = not is_halo_detected
                elif event['expected_mode'] == 'Halo' and _EXPECTED:
                    # CDAW "halo" widths are measured over the whole event (C2 and C3); in a single
                    # C2 frame the front is often still partial. Rule 1 defines Full Halo mode by the
                    # C2 angular width (>= 270 deg), so Limb mode on a partial C2 halo is correct.
                    aw = res.get('angular_width', 0)
                    aw = aw if isinstance(aw, (int, float)) else 360.0
                    success = is_halo_detected or aw < 270.0
                    if success and not is_halo_detected:
                        event['verdict_note'] = (f"CDAW halo, but only {aw:.0f} deg wide in this C2 frame "
                                                 f"(< 270 deg) -> Limb mode per Rule 1")
                else:
                    # Halo or Halo/Sequence (legacy filename labels)
                    success = is_halo_detected or (res.get('gcs_half_angle', 0) >= 40.0)

                # Catalogued CME frames (expect_cme, e.g. data/clear_cme_test): a miss is a failure,
                # not a pass of the routing check.
                lasco_px = int(np.isin(res['pred_mask'][:, res['pred_mask'].shape[1] // 2:], [1, 2]).sum())
                if success and event.get('expect_cme') and not clusters:
                    success = False
                    event['verdict_note'] = f"No LASCO CME cluster reaches {MIN_GCS_EVIDENCE_PX} px (total mask {lasco_px} px)"

                expected_pa = event.get('expected_pa')
                if expected_pa is None:
                    # Legacy exports stored the catalogue PA in their description.
                    pa_match = re.search(r'\bCDAW\b.*?\bPA\s+([0-9]+(?:\.[0-9]+)?)\b', event.get('desc', ''))
                    expected_pa = pa_match.group(1) if pa_match else None
                if success and event.get('expect_cme') and expected_pa not in (None, '', 'Halo'):
                    try:
                        errors = [abs((c['pa'] - float(expected_pa) + 180) % 360 - 180) for c in clusters]
                    except (TypeError, ValueError):
                        errors = []
                    if not errors or min(errors) > 45:
                        success = False
                        event['verdict_note'] = f"No LASCO cluster within 45 deg of CDAW PA {expected_pa}"

                # Fit-quality check: a fitted shell must actually overlap the detected CME.
                if (success and event.get('verdict') != 'nan' and res.get('gcs_height', 0.0) > 0
                        and res.get('gcs_mean_iou', 1.0) < 0.25):
                    success = False
                    event['verdict_note'] = f"GCS fit poor (mean IoU {res.get('gcs_mean_iou', 0):.2f} < 0.25)"

                elapsed = time.time() - t_start
                if success:
                    passed_count += 1
                else:
                    failed_count += 1

                # Emit processed frame data to GUI
                self.sig_frame_processed.emit(idx, event, res)
                self.sig_test_finished.emit(idx, event, success, elapsed)
                verdict_str = event.get('verdict') or ("PASSED" if success else "FAILED")
                hz = res.get('gcs_hazard_level', 'None')
                mode_det = "Halo" if is_halo_detected else "Limb"
                note = event.get('verdict_note', '')
                print(f"[{idx+1:02d}/{len(self.events)}] {event['id']} - {event['title']}: {verdict_str} ({elapsed:.1f}s) | Expected={event['expected_mode']} | Detected={mode_det} | Hazard={hz}" + (f" | Note: {note}" if note else ""), flush=True)

            except Exception as e:
                print(f"[AutoTestWorker] Error on {event['title']}: {e}", flush=True)
                failed_count += 1
                self.sig_test_finished.emit(idx, event, False, time.time() - t_start)

            # Delay between frames for smooth visual observation
            sleep_chunks = int(self.delay_sec * 10)
            for _ in range(sleep_chunks):
                if self.is_stopped:
                    break
                time.sleep(0.1)

        total_elapsed = time.time() - total_start
        all_passed = (failed_count == 0 and not self.is_stopped)
        print(f"\n[AUDIT FINISHED] Passed: {passed_count}/{len(self.events)} | Failed: {failed_count} | Total Time: {total_elapsed:.1f}s", flush=True)
        self.sig_all_finished.emit(all_passed, passed_count, failed_count, total_elapsed)


# =====================================================================
# 3. Main TestsGui Window (Faithful replication of gcs_gui.py)
# =====================================================================
CSV_RESULT_KEYS = ('gcs_is_halo_mode', 'gcs_hazard_level', 'central_pa', 'angular_width', 'leading_edge_r',
                   'gcs_velocity_kms', 'gcs_lon', 'gcs_lat', 'gcs_tilt', 'gcs_half_angle',
                   'gcs_aspect_ratio', 'gcs_height', 'gcs_mean_iou')
CSV_COLUMNS = ('frame', 'image_time_utc', 'verdict', 'expert', 'hazard', 'central_pa_deg', 'angular_width_deg',
               'leading_edge_rs', 'velocity_kms', 'gcs_lon_deg', 'gcs_lat_deg', 'gcs_tilt_deg',
               'gcs_half_angle_deg', 'gcs_kappa', 'gcs_height_rs', 'gcs_mean_iou', 'note', 'image_path')


def _csv_folder(rows):
    from cme.download_output import OUTPUT_ROOT
    root = OUTPUT_ROOT.resolve()
    first = min(rows, key=lambda r: r['index'])
    folder = os.path.dirname(os.path.abspath(first['file']))
    if root in Path(folder).resolve().parents:
        return folder
    when = extract_timestamp_from_filename(os.path.basename(first['file']))
    return create_download_folder('results', when)


def write_results_csv(rows, results):
    import csv
    folder = _csv_folder(rows)
    stamp = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
    path = os.path.join(folder, f'cme_results_{stamp}.csv')
    n = 1
    while os.path.exists(path):
        path = os.path.join(folder, f'cme_results_{stamp}_{n}.csv')
        n += 1
    with open(path, 'w', newline='', encoding='utf-8-sig') as handle:
        writer = csv.writer(handle)
        writer.writerow(CSV_COLUMNS)
        for row in sorted(rows, key=lambda r: r['index']):
            res = results.get(row['index'], {})
            empty = row['verdict'] in ('nan', 'FAILED') or not res
            ts = extract_timestamp_from_filename(os.path.basename(row['file']))
            def val(key):
                v = res.get(key)
                return 'nan' if empty or v is None else v
            expert = 'nan' if empty else ('Halo' if res.get('gcs_is_halo_mode') else 'Limb')
            writer.writerow([row['index'] + 1, ts.strftime('%Y-%m-%d %H:%M:%S') if ts else '',
                             row['verdict'], expert, val('gcs_hazard_level'), val('central_pa'),
                             val('angular_width'), val('leading_edge_r'), val('gcs_velocity_kms'),
                             val('gcs_lon'), val('gcs_lat'), val('gcs_tilt'), val('gcs_half_angle'),
                             val('gcs_aspect_ratio'), val('gcs_height'), val('gcs_mean_iou'),
                             row.get('note', ''), os.path.abspath(row['file'])])
    return os.path.abspath(path)


class DateRangeDownloadWorker(QtCore.QThread):
    progress = QtCore.pyqtSignal(str)
    downloaded = QtCore.pyqtSignal(list)
    frame_ready = QtCore.pyqtSignal(dict)

    def __init__(self, start, end, parent=None, interval_seconds=720, max_frames=1000):
        super().__init__(parent)
        self.start_time, self.end_time = start, end
        self.timestamps = download_times(start, end, interval_seconds, max_frames)
        self.interval_seconds = interval_seconds

    def run(self):
        # Anchor on LASCO C2 like the operational daemon: Helioviewer COR2 can lag C2 by days,
        # and a COR2-anchored pair then falls outside the requested range for every frame.
        from cme.temporal_input import fetch_operational_pair, save_composite
        import json
        events, seen = [], set()
        self.skipped = []
        run = DownloadRun('gcs_range')
        self.output_folder = None
        self.output_folders = run.folders
        request = {'start_utc': self.start_time.isoformat(), 'end_utc': self.end_time.isoformat(),
                   'interval_seconds': self.interval_seconds, 'requested_frames': len(self.timestamps)}
        total = len(self.timestamps)
        for i, requested in enumerate(self.timestamps):
            if self.isInterruptionRequested():
                return
            self.progress.emit(f'Downloading {i + 1}/{total}: {requested:%Y-%m-%d %H:%M} UTC')
            try:
                comp, meta = fetch_operational_pair(requested)
                observed = datetime.strptime(meta['lasco_time'], '%Y-%m-%d %H:%M:%S')
                in_range = self.start_time <= observed <= self.end_time
                if self.start_time == self.end_time:
                    in_range = abs((observed - self.start_time).total_seconds()) <= 30 * 60
                reason = None
                if observed in seen:
                    continue
                if comp is None:
                    reason = meta.get('skip_reason') or 'no compatible previous C2 frame 5-40 min earlier'
                elif not in_range:
                    reason = f'closest C2 image is {observed:%Y-%m-%d %H:%M} UTC, outside the range'
                if reason:
                    self.skipped.append(reason)
                    self.progress.emit(f'Frame {i + 1}/{total} skipped: {reason}')
                    continue
                seen.add(observed)
                new_day = observed.strftime('%Y-%m-%d') not in run.folders
                folder = run.folder_for(observed)
                if new_day:
                    with open(os.path.join(folder, 'request.json'), 'w', encoding='utf-8') as handle:
                        json.dump(request, handle, indent=2)
                self.output_folder = self.output_folder or folder
                path = os.path.join(folder,f'combined_{observed:%Y%m%d_%H%M%S}_d4c2A_temporal.png')
                save_composite(path, comp)
                with open(os.path.splitext(path)[0] + '.json', 'w', encoding='utf-8') as handle:
                    json.dump({'requested_utc': requested.isoformat(), **meta}, handle, indent=2)
                events.append(dict(id=f'FETCH-{i+1:02d}', title=f'{observed:%Y-%m-%d %H:%M:%S} UTC',
                                   path=path, expected_mode='Any', expected_hazard='None',
                                   expect_cme=False, desc='Selected time range, Helioviewer temporal input'))
                self.frame_ready.emit(events[-1])
            except Exception as exc:
                self.progress.emit(f'Frame {i+1}/{total} unavailable: {exc}')
        self.downloaded.emit(sorted(events, key=lambda event: event['path']))


class TestsGui(QtWidgets.QMainWindow):
    def __init__(self, benchmark_events: List[Dict[str, Any]] = None):
        super().__init__()
        self.setLocale(QtCore.QLocale.c())
        self._download_preview = False
        self._no_cme = False
        self._frame_results = {}
        self.benchmark_events = benchmark_events if benchmark_events is not None else BENCHMARK_EVENTS
        self.setWindowTitle("CMEs Model V5 - Automated 3D GCS Space Weather Pipeline (MAIN DASHBOARD)")
        self.resize(1340, 820)

        # Core GCS engine & models
        self.gcs_model = GCSModel()
        self.gcs_engine = GCSAutomation(stereo_lon=65.0, lasco_lon=0.0)
        self.pipeline = CMEAutomationPipeline(enable_gcs=True)

        self.current_idx = 0
        self.current_result = None
        self._audit_rows = []
        self.worker = None
        self.download_worker = None

        self._spacecraft = ['STA', 'SOHO']
        self._images_data = []
        self._pred_mask = None
        self._low_conf = False
        self._unconstrained_view = None
        self._current_image_path = ""
        self._rings_3d = []
        self._spine_3d = np.zeros((0, 3))

        self.init_ui()
        self.apply_theme()
        self._fit_side_panel()

        # Load first test case image initially
        if self.benchmark_events and os.path.exists(self.benchmark_events[0]['path']):
            self.load_event_preview(0)

    def apply_theme(self):
        self.setStyleSheet("""
            QMainWindow {
                background-color: #0b0f19;
            }
            QWidget {
                color: #1e293b;
                font-family: 'Segoe UI', Arial, sans-serif;
            }
            QGroupBox {
                background-color: #f8fafc;
                border: 1px solid #cbd5e1;
                border-radius: 6px;
                margin-top: 14px;
                padding-top: 12px;
                font-weight: bold;
                color: #0369a1;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                subcontrol-position: top left;
                padding: 2px 8px;
                background-color: #e2e8f0;
                border-radius: 4px;
            }
            QPushButton {
                background-color: #e2e8f0;
                color: #0f172a;
                border: 1px solid #cbd5e1;
                border-radius: 4px;
                padding: 5px 12px;
                font-weight: bold;
                font-size: 11px;
            }
            QPushButton:hover {
                background-color: #cbd5e1;
            }
            QPushButton#btn_run {
                background-color: #0284c7;
                color: #ffffff;
                border: 1px solid #38bdf8;
                font-size: 12px;
                padding: 6px 14px;
            }
            QPushButton#btn_run:hover {
                background-color: #0369a1;
            }
            QPushButton#btn_pause {
                background-color: #f59e0b;
                color: #ffffff;
                border: 1px solid #fbbf24;
            }
            QPushButton#btn_stop {
                background-color: #dc2626;
                color: #ffffff;
                border: 1px solid #f87171;
            }
            QTableWidget {
                background-color: #ffffff;
                border: 1px solid #cbd5e1;
                border-radius: 4px;
                gridline-color: #f1f5f9;
                font-size: 11px;
            }
            QHeaderView::section {
                background-color: #f1f5f9;
                color: #475569;
                font-weight: bold;
                border: 1px solid #e2e8f0;
                padding: 4px;
            }
            QProgressBar {
                background-color: #e2e8f0;
                border: 1px solid #cbd5e1;
                border-radius: 4px;
                text-align: center;
                color: #0f172a;
                font-weight: bold;
                height: 18px;
            }
            QProgressBar::chunk {
                background-color: #0284c7;
                border-radius: 3px;
            }
        """)

    def init_ui(self):
        main_widget = QtWidgets.QWidget()
        self.setCentralWidget(main_widget)
        main_layout = QtWidgets.QHBoxLayout(main_widget)
        main_layout.setContentsMargins(6, 6, 6, 6)
        main_layout.setSpacing(8)

        # -------------------------------------------------------------
        # Left Side: Matplotlib FigureCanvas (Replicating gcs_gui.py)
        # -------------------------------------------------------------
        left_box = QtWidgets.QVBoxLayout()
        left_box.setContentsMargins(0, 0, 0, 0)
        left_box.setSpacing(4)

        self._figure = Figure(figsize=(9, 6), facecolor="#EFEFEF")
        self.canvas = FigureCanvas(self._figure)
        self.toolbar = NavigationToolbar(self.canvas, self)
        self.toolbar.setStyleSheet("background-color: #e2e8f0; border: 1px solid #cbd5e1; border-radius: 4px;")

        left_box.addWidget(self.toolbar)
        left_box.addWidget(self.canvas, stretch=1)
        main_layout.addLayout(left_box, stretch=1)

        # -------------------------------------------------------------
        # Right Side: Control & Telemetry Panel (Replicating gcs_gui.py)
        # -------------------------------------------------------------
        self._control_panel = QtWidgets.QWidget()
        self._control_layout = QtWidgets.QVBoxLayout(self._control_panel)
        self._control_layout.setContentsMargins(8, 6, 8, 6)
        self._control_layout.setSpacing(6)

        # 1. Dashboard Header & Invariant Status
        gb_header = QGroupBox("Automated Space Weather Test Audit")
        gb_h_layout = QtWidgets.QVBoxLayout(gb_header)
        gb_h_layout.setSpacing(4)

        self.lbl_current_event = WrapLabel("Event: Ready to execute automated audit")
        self.lbl_current_event.setStyleSheet("font-weight: bold; color: #0284c7; font-size: 12px;")
        gb_h_layout.addWidget(self.lbl_current_event)

        self.lbl_model_badge = WrapLabel("Model: Limb Expert / Halo Expert (Auto-Routing)")
        self.lbl_model_badge.setStyleSheet("color: #475569; font-size: 11px; font-weight: bold;")
        gb_h_layout.addWidget(self.lbl_model_badge)

        self.lbl_verdict_badge = WrapLabel("Status: SYSTEM READY")
        self.lbl_verdict_badge.setStyleSheet("background-color: #e2e8f0; color: #475569; padding: 4px 8px; border-radius: 4px; font-weight: bold; font-size: 11px;")
        gb_h_layout.addWidget(self.lbl_verdict_badge)

        self._control_layout.addWidget(gb_header)

        gb_download = QGroupBox('Download observations (UTC)')
        download_layout = QtWidgets.QFormLayout(gb_download)
        now = QtCore.QDateTime.currentDateTimeUtc()
        self.fetch_start = QtWidgets.QDateTimeEdit(now.addSecs(-12 * 3600))
        self.fetch_end = QtWidgets.QDateTimeEdit(now)
        for editor in (self.fetch_start, self.fetch_end):
            editor.setLocale(QtCore.QLocale.c())
            editor.setKeyboardTracking(False)
            editor.setCalendarPopup(True)
            editor.setDisplayFormat('yyyy-MM-dd HH:mm:ss')
            editor.setTimeSpec(QtCore.Qt.UTC)
        download_layout.addRow('Start (UTC)', self.fetch_start)
        download_layout.addRow('End (UTC)', self.fetch_end)
        interval_row = QtWidgets.QWidget()
        interval_layout = QtWidgets.QHBoxLayout(interval_row)
        interval_layout.setContentsMargins(0, 0, 0, 0)
        self.fetch_interval = QtWidgets.QSpinBox()
        self.fetch_interval.setRange(1, 1000000)
        self.fetch_interval.setValue(12)
        self.fetch_interval.setKeyboardTracking(False)
        self.fetch_interval_unit = QtWidgets.QComboBox()
        self.fetch_interval_unit.addItems(list(INTERVAL_SECONDS))
        self.fetch_interval_unit.setCurrentText('minutes')
        interval_layout.addWidget(self.fetch_interval)
        interval_layout.addWidget(self.fetch_interval_unit)
        download_layout.addRow('Interval', interval_row)
        self.fetch_max_frames = QtWidgets.QSpinBox()
        self.fetch_max_frames.setRange(1, 100000)
        self.fetch_max_frames.setValue(1000)
        self.fetch_max_frames.setKeyboardTracking(False)
        download_layout.addRow('Max Frames', self.fetch_max_frames)
        self.btn_fetch = QPushButton('Download Images')
        self.btn_fetch.clicked.connect(self.fetch_observations)
        download_layout.addRow(self.btn_fetch)
        self.lbl_fetch = WrapLabel('Choose any UTC range and interval. Thailand time = UTC + 7 h')
        self.lbl_fetch.setWordWrap(True)
        download_layout.addRow(self.lbl_fetch)
        self._control_layout.addWidget(gb_download)

        # 2. Automated Execution Controls
        gb_ctrl = QGroupBox("Execution & Playback Controls")
        gb_c_layout = QtWidgets.QVBoxLayout(gb_ctrl)
        gb_c_layout.setSpacing(6)

        btn_row = QtWidgets.QHBoxLayout()
        self.btn_run = QPushButton("▶ Run Automated Audit")
        self.btn_run.setObjectName("btn_run")
        self.btn_run.clicked.connect(self.start_audit)

        self.btn_pause = QPushButton("⏸ Pause")
        self.btn_pause.setObjectName("btn_pause")
        self.btn_pause.setEnabled(False)
        self.btn_pause.clicked.connect(self.toggle_pause)

        self.btn_stop = QPushButton("⏹ Stop")
        self.btn_stop.setObjectName("btn_stop")
        self.btn_stop.setEnabled(False)
        self.btn_stop.clicked.connect(self.stop_audit)

        btn_row.addWidget(self.btn_run)
        btn_row.addWidget(self.btn_pause)
        btn_row.addWidget(self.btn_stop)
        gb_c_layout.addLayout(btn_row)

        self.btn_save_csv = QPushButton("Save Results (CSV)")
        self.btn_save_csv.setToolTip("Export the verdict and GCS values of every analysed frame to a CSV file")
        self.btn_save_csv.setStyleSheet("background-color: #16a34a; color: white; font-weight: bold; padding: 6px;")
        self.btn_save_csv.clicked.connect(self.save_results_csv)
        gb_c_layout.addWidget(self.btn_save_csv)
        self.lbl_saved_csv = WrapLabel("")
        self.lbl_saved_csv.setWordWrap(True)
        self.lbl_saved_csv.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        self.lbl_saved_csv.setStyleSheet("color: #0369a1; font-size: 10px;")
        gb_c_layout.addWidget(self.lbl_saved_csv)

        # Speed / Delay Slider
        delay_box = QtWidgets.QHBoxLayout()
        delay_box.addWidget(QLabel("Delay / Frame:"))
        self.slider_delay = QSlider(QtCore.Qt.Horizontal)
        self.slider_delay.setRange(5, 40)
        self.slider_delay.setValue(15)  # 1.5s default
        self.slider_delay.valueChanged.connect(self.on_delay_changed)
        self.lbl_delay_val = QLabel("1.5s")
        self.lbl_delay_val.setStyleSheet("font-weight: bold; width: 35px;")
        delay_box.addWidget(self.slider_delay)
        delay_box.addWidget(self.lbl_delay_val)
        gb_c_layout.addLayout(delay_box)

        # View Toggles
        toggles_row = QtWidgets.QHBoxLayout()
        self.chk_wireframe = QCheckBox("3D Wireframe Mesh")
        self.chk_wireframe.setChecked(True)
        self.chk_wireframe.stateChanged.connect(self.plot_mesh)

        self.chk_mask = QCheckBox("U-Net CME Mask")
        self.chk_mask.setChecked(True)
        self.chk_mask.stateChanged.connect(self.plot_mesh)

        toggles_row.addWidget(self.chk_wireframe)
        toggles_row.addWidget(self.chk_mask)
        gb_c_layout.addLayout(toggles_row)

        self._control_layout.addWidget(gb_ctrl)

        # 3. Read-Only 3D GCS Telemetry Sliders (Replicating gcs_gui.py exactly)
        gb_telemetry = QGroupBox("Read-Only 3D GCS Telemetry (AI Fitted)")
        gb_t_layout = QtWidgets.QVBoxLayout(gb_telemetry)
        gb_t_layout.setSpacing(3)

        self._s_half_angle = ReadOnlySliderBox('Half angle, α [°]', 0.0, 90.0, 25.0, resolution=0.5)
        self._s_height = ReadOnlySliderBox('Apex Height, R_apex [Rs]', 0.0, 30.0, 6.0, resolution=0.1)
        self._s_kappa = ReadOnlySliderBox('Aspect Ratio, κ', 0.01, 0.9, 0.28, resolution=0.01)
        self._s_lat = ReadOnlySliderBox('Heliographic Latitude, θ [°]', -90.0, 90.0, 0.0, resolution=0.5)
        self._s_lon = ReadOnlySliderBox('Stonyhurst Longitude, φ [°]', -180.0, 180.0, 0.0, resolution=0.5)
        self._s_tilt = ReadOnlySliderBox('Tilt angle, γ [°]', -90.0, 90.0, 0.0, resolution=0.5)

        for s in [self._s_half_angle, self._s_height, self._s_kappa, self._s_lat, self._s_lon, self._s_tilt]:
            gb_t_layout.addWidget(s)

        # Space Weather Hazard Card
        self.lbl_hazard = WrapLabel("Earth Hazard: N/A")
        self.lbl_hazard.setWordWrap(True)  # fit-confidence notes make the text long
        self.lbl_hazard.setStyleSheet("color: #0284c7; font-weight: bold; font-size: 11px; margin-top: 2px;")
        gb_t_layout.addWidget(self.lbl_hazard)

        self.lbl_velocity = WrapLabel("Kinematic Velocity: N/A")
        self.lbl_velocity.setStyleSheet("color: #0f172a; font-weight: bold; font-size: 11px;")
        gb_t_layout.addWidget(self.lbl_velocity)

        self._control_layout.addWidget(gb_telemetry)

        # 4. Benchmark Progress & Results Table
        gb_table = QGroupBox("Benchmark Suite Invariant Audit (8 Events)")
        gb_tbl_layout = QtWidgets.QVBoxLayout(gb_table)
        gb_tbl_layout.setSpacing(4)

        self.table_audit = QTableWidget()
        self.table_audit.setColumnCount(3)
        self.table_audit.setHorizontalHeaderLabels(["Benchmark Event", "Model", "Verdict"])
        self.table_audit.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self.table_audit.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeToContents)
        self.table_audit.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeToContents)
        self.table_audit.verticalHeader().setVisible(False)
        self.table_audit.setFixedHeight(140)
        gb_tbl_layout.addWidget(self.table_audit)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, len(self.benchmark_events))
        self.progress_bar.setValue(0)
        gb_tbl_layout.addWidget(self.progress_bar)

        self._control_layout.addWidget(gb_table)

        # Wrap in scroll area matching gcs_gui.py width 360px
        scroll = QtWidgets.QScrollArea()
        self._side_scroll = scroll
        scroll.setWidgetResizable(True)
        scroll.setFixedWidth(370)
        scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        scroll.setVerticalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOn)
        scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        scroll.setWidget(self._control_panel)
        main_layout.addWidget(scroll, stretch=0)

        self.populate_audit_table()

    def fetch_observations(self):
        if (self.worker and self.worker.isRunning()) or (self.download_worker and self.download_worker.isRunning()):
            QtWidgets.QMessageBox.information(self, 'Busy', 'Wait for the current download or analysis to finish.')
            return
        start = self.fetch_start.dateTime().toPyDateTime().replace(tzinfo=None)
        end = self.fetch_end.dateTime().toPyDateTime().replace(tzinfo=None)
        if start > end or end > datetime.utcnow():
            QtWidgets.QMessageBox.warning(self, 'Invalid time range', 'Start must be on or before end; end must not be in the future (UTC).')
            return
        interval = self.fetch_interval.value() * INTERVAL_SECONDS[self.fetch_interval_unit.currentText()]
        try:
            self.download_worker = DateRangeDownloadWorker(start, end, self,
                interval_seconds=interval, max_frames=self.fetch_max_frames.value())
        except ValueError as exc:
            QtWidgets.QMessageBox.warning(self, 'Invalid download settings', str(exc))
            return
        self.btn_fetch.setEnabled(False)
        self.btn_run.setEnabled(False)
        self.download_worker.progress.connect(self.lbl_fetch.setText)
        self.download_worker.frame_ready.connect(self.show_downloaded_frame)
        self.download_worker.downloaded.connect(self.on_observations_downloaded)
        self.download_worker.finished.connect(self.on_download_finished)
        self.download_worker.start()

    def on_observations_downloaded(self, events):
        if getattr(self, '_closing', False):
            return
        if not events:
            self.btn_run.setEnabled(True)
            skipped = getattr(self.download_worker, 'skipped', [])
            why = f'\nLast reason: {skipped[-1]}' if skipped else ''
            self.lbl_fetch.setText('No LASCO C2 images could be loaded in this range. Helioviewer data can lag '
                                   'real time by hours; try an earlier range.' + why)
            return
        # Helioviewer images require the production panel model, including when
        # the dashboard was launched with the live beacon model override.
        from cme import cme_pipeline
        cme_pipeline.MODEL_STEREO_PATH = os.path.join(ROOT_DIR, 'model', 'cme_unet_stereo_panel.pth')
        self.benchmark_events = events
        self.current_result = None
        self.populate_audit_table()
        self.progress_bar.setRange(0, len(events))
        self.show_downloaded_frame(events[0])
        total = len(self.download_worker.timestamps)
        self.lbl_fetch.setText(f'Downloaded {len(events)}/{total} unique observations.\n'
                               f'Press "Run Automated Audit" to analyse them.\n'
                               f'Saved to: {os.path.dirname(events[0]["path"])}')
        self.lbl_verdict_badge.setText(f'Status: {len(events)} IMAGES READY - press Run Automated Audit')
        self.lbl_verdict_badge.setStyleSheet("background-color: #e2e8f0; color: #0369a1; padding: 4px 8px; border-radius: 4px; font-weight: bold; font-size: 11px;")

    @QtCore.pyqtSlot(dict)
    def show_downloaded_frame(self, event):
        """Paint the downloaded image before any model fitting or ephemeris lookup."""
        if getattr(self, '_closing', False):
            return
        image = cv2.imread(event['path'])
        if image is None:
            self.lbl_fetch.setText(f"Cannot read downloaded image: {event['path']}")
            return
        self.current_result = None
        self._download_preview = True
        self._no_cme = False
        self._current_image_path = event['path']
        self._pred_mask = None
        self._rings_3d = []
        self._low_conf = False
        self._unconstrained_view = None
        rgb = _display_rgb(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        self._images_data = list(split_to_512_panels(rgb))
        self._spacecraft = ['STA', 'SOHO']
        self._show_clocks(f"Downloaded: {event['title']}")
        self.lbl_model_badge.setText('Image loaded; waiting for analysis')
        self.lbl_hazard.setText('Earth Hazard: awaiting analysis')
        self.lbl_velocity.setText('Kinematic Velocity: awaiting analysis')
        self.plot_mesh()
        self.canvas.draw()

    def on_download_finished(self):
        if getattr(self, '_closing', False):
            return
        # Analysis never starts by itself after a download: the user presses Run Automated Audit.
        self.btn_fetch.setEnabled(True)
        self.btn_run.setEnabled(True)

    def _fit_side_panel(self):
        # Width follows the content (fonts grow with Windows display scaling), so the panel only scrolls vertically
        scroll = self._side_scroll
        need = (self._control_panel.minimumSizeHint().width() + scroll.verticalScrollBar().sizeHint().width()
                + 2 * scroll.frameWidth() + 2)
        scroll.setFixedWidth(max(370, need))

    def showEvent(self, event):
        super().showEvent(event)
        self._fit_side_panel()

    def closeEvent(self, event):
        if (self.download_worker and self.download_worker.isRunning()) or (self.worker and self.worker.isRunning()):
            self._closing = True
            if self.download_worker:
                self.download_worker.requestInterruption()
            if self.worker:
                self.worker.stop()
            self.hide()
            self._close_deadline = time.monotonic() + 2
            QtCore.QTimer.singleShot(50, self._finish_closing)
            event.ignore()
            return
        super().closeEvent(event)

    def _finish_closing(self):
        running = any(w and w.isRunning() for w in (self.download_worker, self.worker))
        if not running:
            self.close()
        elif time.monotonic() >= self._close_deadline:
            # A network call or GPU fit cannot be interrupted safely as a QThread.
            # End ONLY this GUI process; the independent collector is unaffected.
            os._exit(0)
        else:
            QtCore.QTimer.singleShot(50, self._finish_closing)

    def populate_audit_table(self):
        self.table_audit.setRowCount(len(self.benchmark_events))
        for row, evt in enumerate(self.benchmark_events):
            item_name = QTableWidgetItem(evt['title'])
            item_model = QTableWidgetItem("Dual-Expert")
            item_verdict = QTableWidgetItem("PENDING")
            item_verdict.setTextAlignment(QtCore.Qt.AlignCenter)
            item_verdict.setForeground(QtGui.QColor("#64748b"))

            self.table_audit.setItem(row, 0, item_name)
            self.table_audit.setItem(row, 1, item_model)
            self.table_audit.setItem(row, 2, item_verdict)

    def on_delay_changed(self, val):
        delay = val / 10.0
        self.lbl_delay_val.setText(f"{delay:.1f}s")
        if self.worker:
            self.worker.set_delay(delay)

    def load_event_preview(self, idx: int):
        if idx < 0 or idx >= len(self.benchmark_events):
            return
        evt = self.benchmark_events[idx]
        self.current_idx = idx
        self._current_image_path = evt['path']

        img_bgr = cv2.imread(evt['path'])
        if img_bgr is None:
            return
        raw_rgb = _display_rgb(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
        left_sq, right_sq = split_to_512_panels(raw_rgb)
        self._images_data = [left_sq, right_sq]
        self._spacecraft = ['STA', 'SOHO']  # Rule 10: STEREO left, LASCO right

        # Rule 16: Immediate Autonomous AI Auto-Fit for initial preview
        try:
            fname = os.path.basename(evt['path'])
            ts = extract_timestamp_from_filename(fname)
            if ts is not None:
                self.gcs_engine.update_ephemeris(ts)

            gap60 = '_gap60_' in fname
            preview = (_fallback_pipeline(self.pipeline) if gap60 else self.pipeline).process_image(
                evt['path'], save_overlay=False, return_visuals=True, allow_halo=not gap60)
            params = preview['params']
            use_halo_final = params.get('gcs_is_halo_mode', False)
            self._pred_mask = preview.get('gcs_mask', preview['mask'])

            self._s_lon.setValue(params.get('gcs_lon', 0.0))
            self._s_lat.setValue(params.get('gcs_lat', 0.0))
            self._s_tilt.setValue(params.get('gcs_tilt', 0.0))
            self._s_half_angle.setValue(params.get('gcs_half_angle', 25.0))
            self._s_kappa.setValue(params.get('gcs_aspect_ratio', 0.28))
            self._s_height.setValue(params.get('gcs_height', 6.0))

            if 'gcs_hazard_level' in params:
                mode_str = "Full Halo" if use_halo_final else "Limb CME"
                self.lbl_hazard.setText(f"Earth Hazard: {params['gcs_hazard_level']} ({mode_str})")
            active_model = f"Halo Expert ({os.path.basename(MODEL_HALO_PATH)})" if use_halo_final else f"Limb Expert ({os.path.basename(MODEL_LIMB_PATH)})"
            self.lbl_model_badge.setText(f"Active Model: {active_model}")
        except Exception as e:
            print(f"Error in load_event_preview: {e}")

        self._show_clocks(f"Event: {evt['title']}")
        self.plot_mesh()

    def start_audit(self):
        if self.download_worker and self.download_worker.isRunning() and self.sender() != self.download_worker:
            return
        if self.worker and self.worker.isRunning():
            return

        self._audit_rows = []
        self._frame_results = {}
        self._write_audit_report('running')
        self.btn_run.setEnabled(False)
        self.btn_pause.setEnabled(True)
        self.btn_stop.setEnabled(True)
        self.progress_bar.setValue(0)
        self.lbl_verdict_badge.setText("Status: AUDIT RUNNING...")
        self.lbl_verdict_badge.setStyleSheet("background-color: #0284c7; color: white; padding: 4px 8px; border-radius: 4px; font-weight: bold; font-size: 11px;")

        delay = self.slider_delay.value() / 10.0
        self.worker = AutoTestWorker(self.benchmark_events, delay_sec=delay)
        self.worker.sig_error.connect(self.lbl_fetch.setText)
        self.worker.sig_test_started.connect(self.on_test_started)
        self.worker.sig_frame_processed.connect(self.on_frame_processed)
        self.worker.sig_test_finished.connect(self.on_test_finished)
        self.worker.sig_all_finished.connect(self.on_all_finished)
        self.worker.start()

    def toggle_pause(self):
        if not self.worker:
            return
        if self.worker.is_paused:
            self.worker.resume()
            self.btn_pause.setText("⏸ Pause")
            self.lbl_verdict_badge.setText("Status: AUDIT RUNNING...")
        else:
            self.worker.pause()
            self.btn_pause.setText("▶ Resume")
            self.lbl_verdict_badge.setText("Status: PAUSED")
            self.lbl_verdict_badge.setStyleSheet("background-color: #f59e0b; color: white; padding: 4px 8px; border-radius: 4px; font-weight: bold; font-size: 11px;")

    def stop_audit(self):
        if self.worker and self.worker.isRunning():
            self.worker.stop()
            self.lbl_verdict_badge.setText("Status: STOPPED")
            self.btn_run.setEnabled(True)
            self.btn_pause.setEnabled(False)
            self.btn_stop.setEnabled(False)

    @QtCore.pyqtSlot(int, dict)
    def on_test_started(self, idx: int, evt: dict):
        self.current_idx = idx
        self.table_audit.selectRow(idx)
        # The canvas still shows the previous result until this frame finishes; say so, so the
        # title never labels a different event than the one on screen.
        self.lbl_current_event.setText(f"[{idx+1}/{len(self.benchmark_events)}] Processing: {evt['title']}")
        v_item = self.table_audit.item(idx, 2)
        if v_item:
            v_item.setText("RUNNING...")
            v_item.setForeground(QtGui.QColor("#0284c7"))

    @QtCore.pyqtSlot(int, dict, dict)
    def on_frame_processed(self, idx: int, evt: dict, res: dict):
        self._download_preview = False
        self._no_cme = evt.get('verdict') == 'nan'
        self.current_result = res
        self._frame_results[idx] = {k: res.get(k) for k in CSV_RESULT_KEYS}
        self._show_clocks(f"[{idx+1}/{len(self.benchmark_events)}] {evt['title']}")
        self._current_image_path = evt['path']

        # Update GUI's ephemeris for accurate mesh rendering
        fname = os.path.basename(evt['path'])
        ts = extract_timestamp_from_filename(fname)
        if ts is not None:
            self.gcs_engine.update_ephemeris(ts)

        # 1. Update Images & Panel assignment
        img_bgr = cv2.imread(evt['path'])
        if img_bgr is not None:
            raw_rgb = _display_rgb(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
            left_sq, right_sq = split_to_512_panels(raw_rgb)
            self._images_data = [left_sq, right_sq]
            self._spacecraft = ['STA', 'SOHO']

        # 2. Update Mask & Wireframe
        self._pred_mask = res.get('fit_mask', res.get('pred_mask', None))
        self._rings_3d = res.get('rings_3d', [])
        self._spine_3d = res.get('spine_3d', np.zeros((0, 3)))
        self._low_conf = bool(res.get('gcs_low_confidence', False))
        self._unconstrained_view = res.get('gcs_unconstrained_view')

        # 3. Update Read-Only Sliders & Numbers
        lon = res.get('gcs_lon', 0.0)
        lat = res.get('gcs_lat', 0.0)
        height = res.get('gcs_height', 6.0)
        half_angle = res.get('gcs_half_angle', 25.0)
        kappa = res.get('gcs_aspect_ratio', 0.28)
        tilt = res.get('gcs_tilt', 0.0)

        self._s_lon.setValue(lon)
        self._s_lat.setValue(lat)
        self._s_height.setValue(height)
        self._s_half_angle.setValue(half_angle)
        self._s_kappa.setValue(kappa)
        self._s_tilt.setValue(tilt)

        # 4. Update Model Badge & Hazard Card
        is_halo = res.get('gcs_is_halo_mode', False)
        active_model = f"Halo Expert ({os.path.basename(MODEL_HALO_PATH)})" if is_halo else f"Limb Expert ({os.path.basename(MODEL_LIMB_PATH)})"
        self.lbl_model_badge.setText(f"Active Model: {active_model}")

        hazard_lvl = res.get('gcs_hazard_level', 'N/A')
        if self._low_conf:
            hazard_lvl = f"{hazard_lvl} - low-confidence fit (IoU {res.get('gcs_mean_iou', 0):.2f})"
        if self._unconstrained_view and res.get('gcs_height', 0) > 0:
            seen = 'LASCO' if self._unconstrained_view == 'STEREO' else 'STEREO'
            why = ('STEREO mask much larger than LASCO, not used' if res.get('gcs_stereo_ignored')
                   else f"no CME segmented in {self._unconstrained_view}")
            hazard_lvl = f"{hazard_lvl} - longitude from {seen} only ({why}; front/back not determined)"
        if self._no_cme:
            hazard_lvl = 'None - no CME in this frame'
        self.lbl_hazard.setText(f"Earth Hazard: {hazard_lvl}")
        if 'High' in hazard_lvl:
            self.lbl_hazard.setStyleSheet("color: #dc2626; font-weight: bold; font-size: 11px;")
        elif 'Moderate' in hazard_lvl:
            self.lbl_hazard.setStyleSheet("color: #f59e0b; font-weight: bold; font-size: 11px;")
        else:
            self.lbl_hazard.setStyleSheet("color: #16a34a; font-weight: bold; font-size: 11px;")

        vel = res.get('gcs_velocity_kms', 0.0)
        self.lbl_velocity.setText(f"Kinematic Velocity: {vel:.1f} km/s" if vel > 0 else "Kinematic Velocity: Tracking...")
        if self._no_cme:
            self.lbl_velocity.setText('Kinematic Velocity: no CME')

        # 5. Re-render Matplotlib Canvas with 3D Wireframe
        self.plot_mesh()

    @QtCore.pyqtSlot(int, dict, bool, float)
    def on_test_finished(self, idx: int, evt: dict, success: bool, elapsed: float):
        self._audit_rows.append({'index': idx, 'file': evt['path'], 'passed': bool(success),
                                 'verdict': evt.get('verdict') or ('PASSED' if success else 'FAILED'),
                                 'note': evt.get('verdict_note', ''), 'elapsed_seconds': elapsed})
        self._write_audit_report('running')
        print(f"GUI AUDIT {idx + 1}/{len(self.benchmark_events)}: {'PASS' if success else 'FAIL'} {evt.get('verdict_note', '')}", flush=True)
        self.progress_bar.setValue(idx + 1)
        m_item = self.table_audit.item(idx, 1)
        v_item = self.table_audit.item(idx, 2)

        if m_item and self.current_result:
            is_halo = self.current_result.get('gcs_is_halo_mode', False)
            m_item.setText("Halo Exp" if is_halo else "Limb Exp")

        if v_item:
            note = evt.get('verdict_note', '')
            verdict = evt.get('verdict')
            if success and verdict == 'nan':
                v_item.setText(f"nan ({elapsed:.1f}s)")
                v_item.setForeground(QtGui.QColor("#64748b"))
            elif success and verdict == 'CME FOUND':
                v_item.setText(f"CME FOUND ({elapsed:.1f}s)")
                v_item.setForeground(QtGui.QColor("#16a34a"))
            elif success:
                v_item.setText(f"PASSED{'*' if note else ''} ({elapsed:.1f}s)")
                v_item.setForeground(QtGui.QColor("#16a34a"))
            else:
                v_item.setText(f"FAILED ({elapsed:.1f}s)")
                v_item.setForeground(QtGui.QColor("#dc2626"))
            v_item.setToolTip(note)

    @QtCore.pyqtSlot(bool, int, int, float)
    def on_all_finished(self, all_passed: bool, passed: int, failed: int, elapsed: float):
        self._write_audit_report('complete', passed=passed, failed=failed, elapsed_seconds=elapsed)
        print(f"GUI AUDIT COMPLETE: {passed} passed, {failed} failed, {elapsed:.1f}s", flush=True)
        self.btn_run.setEnabled(True)
        self.btn_pause.setEnabled(False)
        self.btn_stop.setEnabled(False)

        verdicts = [row['verdict'] for row in self._audit_rows]
        if 'CME FOUND' in verdicts or 'nan' in verdicts:
            found, missing = verdicts.count('CME FOUND'), verdicts.count('nan')
            text = f"FINISHED: {found} CME found, {missing} nan"
            if failed:
                text += f", {failed} failed"
            self.lbl_verdict_badge.setText(f"{text} ({elapsed:.1f}s)")
            color = '#dc2626' if failed else ('#16a34a' if found else '#64748b')
            self.lbl_verdict_badge.setStyleSheet(f"background-color: {color}; color: white; padding: 4px 8px; border-radius: 4px; font-weight: bold; font-size: 11px;")
        elif all_passed:
            self.lbl_verdict_badge.setText(f"ALL {len(self.benchmark_events)} UNIQUE BENCHMARKS PASSED ({elapsed:.1f}s)")
            self.lbl_verdict_badge.setStyleSheet("background-color: #16a34a; color: white; padding: 4px 8px; border-radius: 4px; font-weight: bold; font-size: 11px;")
        else:
            self.lbl_verdict_badge.setText(f"AUDIT FINISHED: {passed} Passed, {failed} Failed ({elapsed:.1f}s)")
            self.lbl_verdict_badge.setStyleSheet("background-color: #dc2626; color: white; padding: 4px 8px; border-radius: 4px; font-weight: bold; font-size: 11px;")

    def save_results_csv(self):
        if not self._audit_rows:
            QtWidgets.QMessageBox.information(self, 'Nothing to save', 'Analyse some frames first, then press Save.')
            return
        try:
            path = write_results_csv(self._audit_rows, self._frame_results)
        except OSError as exc:
            QtWidgets.QMessageBox.warning(self, 'Save failed', str(exc))
            return
        self.lbl_saved_csv.setText('Saved CSV:\n' + path)
        self.lbl_saved_csv.setToolTip(path)
        QtWidgets.QMessageBox.information(self, 'Results saved', f'CSV saved to:\n{path}')

    def _write_audit_report(self, status, **summary):
        report_path = os.environ.get('CME_AUDIT_REPORT')
        if report_path:
            import json
            from pathlib import Path
            path = Path(report_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            pending = path.with_suffix('.tmp')
            pending.write_text(json.dumps({'status': status, 'total': len(self.benchmark_events),
                                           'results': self._audit_rows, **summary}, indent=2), encoding='utf-8')
            os.replace(pending, path)

    def _clock_lines(self):
        # LASCO time is in the image name. STEREO time is only in the sidecar JSON, and can differ by minutes.
        path = self._current_image_path or ''
        lasco = stereo = None
        side = os.path.splitext(path)[0] + '.json'
        if path and os.path.isfile(side):
            try:
                with open(side, encoding='utf-8') as handle:
                    meta = json.load(handle)
                lasco = meta.get('lasco_time')
                stereo = meta.get('stereo_time') if meta.get('stereo_available', True) else None
            except (OSError, ValueError, json.JSONDecodeError):
                pass
        if not lasco:
            ts = extract_timestamp_from_filename(os.path.basename(path)) if path else None
            lasco = ts.strftime('%Y-%m-%d %H:%M:%S') if ts else None

        def line(when, empty):
            if not when:
                return empty
            text = str(when).replace('T', ' ')[:19]
            day, _, clock = text.partition(' ')
            return f'วันที่ {day}   เวลา {clock} UTC'

        return line(stereo, 'ไม่มีภาพ'), line(lasco, 'ไม่ทราบเวลา')

    def _show_clocks(self, prefix):
        stereo_when, lasco_when = self._clock_lines()
        self.lbl_current_event.setText(f'{prefix}\nSTEREO-A: {stereo_when}\nLASCO C2: {lasco_when}')

    def plot_mesh(self):
        if not self._images_data:
            return

        fig = self._figure
        fig.clear()
        spacecraft = self._spacecraft
        spec = GridSpec(ncols=len(spacecraft), nrows=1, figure=fig)
        fig.subplots_adjust(left=0.06, right=0.94, top=0.82, bottom=0.10, wspace=0.16)

        fname = os.path.basename(self._current_image_path) if self._current_image_path else ""
        stereo_when, lasco_when = self._clock_lines()
        _, _, fov_stereo, fov_lasco = get_instrument_scales(fname)

        # Update geometry in local GCS model
        lon = self._s_lon.val
        lat = self._s_lat.val
        height = self._s_height.val
        half_angle = self._s_half_angle.val
        kappa = self._s_kappa.val
        tilt = self._s_tilt.val

        self.gcs_model.set_parameters(lon, lat, tilt, half_angle, kappa, height)
        rings_3d, spine_3d = self.gcs_model.generate_mesh()

        for i, sc in enumerate(spacecraft):
            ax = fig.add_subplot(spec[:, i])
            base_img = self._images_data[i].copy()
            h_img = base_img.shape[0]

            if sc == 'STA':
                r_max = fov_stereo
                title = f"STEREO-A COR2\n{stereo_when}\nFOV ±{int(r_max) if r_max == 15.0 else r_max} R☉"
            else:
                r_max = fov_lasco
                title = f"SOHO LASCO C2\n{lasco_when}\nFOV ±{r_max} R☉"

            extent = [-r_max, r_max, -r_max, r_max]

            # 1. CME Mask Overlay
            if self.chk_mask.isChecked() and self._pred_mask is not None:
                p_h, p_w = self._pred_mask.shape[:2]
                mask_mid = p_w // 2
                mask_half = self._pred_mask[:, :mask_mid] if i == 0 else self._pred_mask[:, mask_mid:]
                mask_sq = mask_half if (mask_half.shape[0] == h_img and mask_half.shape[1] == h_img) else cv2.resize(mask_half, (h_img, h_img), interpolation=cv2.INTER_NEAREST)
                cme_idx = np.isin(mask_sq, [1, 2])

                # Suppress metal occulter disk
                occ_rad = 25 if sc == 'STA' else 44
                Y_g, X_g = np.ogrid[:h_img, :h_img]
                occ_mask = ((X_g - 256.0)**2 + (Y_g - 256.0)**2) <= (occ_rad**2)
                cme_idx[occ_mask] = False

                base_img[cme_idx] = (base_img[cme_idx] * 0.45 + np.array([0, 220, 255]) * 0.55).astype(np.uint8)

            ax.imshow(base_img, extent=extent, origin='upper', interpolation='nearest')
            ax.set_aspect('equal', adjustable='box')
            ax.margins(0)
            ax.set_autoscale_on(False)

            # Coordinate labels in Solar Radii
            ax.set_xlabel('Solar-X [R☉]', fontsize=10, fontweight='bold')
            ax.set_ylabel('Solar-Y [R☉]', fontsize=10, fontweight='bold')
            if i == len(spacecraft) - 1:
                ax.yaxis.tick_right()
                ax.yaxis.set_label_position('right')

            # Solar Photosphere disk (R = 1.0 Rs)
            sun_disk = patches.Circle((0, 0), 1.0, color='white', fill=False, linestyle='--', linewidth=1.0)
            ax.add_patch(sun_disk)

            # 2. 3D GCS Wireframe Mesh Overlay (Vibrant Green & Cyan)
            if not self._download_preview and not self._no_cme and self.chk_wireframe.isChecked() and len(rings_3d) > 0:
                obs_lon = self.gcs_engine.stereo_lon if sc == 'STA' else self.gcs_engine.lasco_lon
                obs_lat = self.gcs_engine.stereo_lat if sc == 'STA' else self.gcs_engine.lasco_lat

                # Rule 15: green wireframe on both panels; cyan is reserved for the U-Net mask.
                color_wireframe = '#00FF00'
                color_spine = '#FFFF00'
                # Low-confidence fit (cme_pipeline.GCS_LOW_CONFIDENCE_IOU): dashed and faint.
                # A panel with no segmented CME did not constrain the fit: its shell is a guess.
                unconstrained = self._unconstrained_view == ('STEREO' if sc == 'STA' else 'LASCO')
                wf_style, wf_alpha = ('--', 0.5) if (self._low_conf or unconstrained) else ('-', 0.9)

                # Rings
                for r3 in rings_3d:
                    r_obs = self.gcs_model.transform_to_observer(r3, obs_lon=obs_lon, obs_lat=obs_lat)
                    ax.plot(np.append(r_obs[:, 0], r_obs[0, 0]), np.append(r_obs[:, 1], r_obs[0, 1]),
                            color=color_wireframe, lw=0.9, alpha=wf_alpha, linestyle=wf_style)

                # Meridians
                if len(rings_3d) > 1:
                    num_pts = len(rings_3d[0])
                    for m_idx in [0, num_pts // 4, num_pts // 2, 3 * num_pts // 4]:
                        m_pts = np.array([r[m_idx] for r in rings_3d])
                        m_obs = self.gcs_model.transform_to_observer(m_pts, obs_lon=obs_lon, obs_lat=obs_lat)
                        ax.plot(m_obs[:, 0], m_obs[:, 1], color=color_wireframe, lw=0.9, alpha=wf_alpha, linestyle=wf_style)

                # Spine
                spine_obs = self.gcs_model.transform_to_observer(spine_3d, obs_lon=obs_lon, obs_lat=obs_lat)
                ax.plot(spine_obs[:, 0], spine_obs[:, 1], color=color_spine, lw=2.0, alpha=1.0, linestyle=wf_style)

            ax.set_title(title, fontsize=10, fontweight='bold', pad=8)
            ax.set_xlim(-r_max, r_max)
            ax.set_ylim(-r_max, r_max)
            ax.grid(True, linestyle=':', alpha=0.35, color='gray')

        self.canvas.draw_idle()


def main():
    QtCore.QLocale.setDefault(QtCore.QLocale.c())
    app = QtWidgets.QApplication(sys.argv)
    gui = TestsGui([] if '--select-range' in sys.argv else None)
    gui.show()
    if "--fast" in sys.argv:
        gui.slider_delay.setValue(2)
    if "--auto-start" in sys.argv:
        QtCore.QTimer.singleShot(800, gui.start_audit)
    sys.exit(app.exec_())


if __name__ == '__main__':
    main()
