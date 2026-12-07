
from pathlib import Path as _Path
import sys as _sys
_PROJECT_ROOT = str(_Path(__file__).resolve().parents[1])
if _PROJECT_ROOT not in _sys.path:
    _sys.path.insert(0, _PROJECT_ROOT)


import sys
import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import glob
import json
import math
import urllib.request
import urllib.parse
from datetime import datetime, timezone, timedelta
from typing import List

import numpy as np
import cv2

import matplotlib
matplotlib.use('Qt5Agg')
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas, \
    NavigationToolbar2QT as NavigationToolbar
from matplotlib.figure import Figure
from matplotlib.gridspec import GridSpec

from PyQt5 import QtCore, QtWidgets
from PyQt5.QtWidgets import (
    QLabel, QComboBox, QFileDialog, QMessageBox, QCheckBox
)

from cme.download_output import create_download_folder, download_times, INTERVAL_SECONDS, DownloadRun
from gcs.gcs_model import GCSModel
from gcs.gcs_automation import GCSAutomation
from cme.cme_pipeline import CMEAutomationPipeline
from cme.cme_parameters import extract_timestamp_from_filename, get_instrument_scales, split_to_512_panels, resize_to_512, stack_512_composite

def _utc_qdatetime(value):
    """Interpret naive observation times as UTC, not the Windows local timezone."""
    if value.tzinfo is not None:
        value = value.astimezone(timezone.utc).replace(tzinfo=None)
    return QtCore.QDateTime(QtCore.QDate(value.year, value.month, value.day),
                           QtCore.QTime(value.hour, value.minute, value.second), QtCore.Qt.UTC)


straight_vertices, front_vertices, circle_vertices = 10, 10, 20
filename = os.path.join(ROOT, 'gcs_params.json')
draw_modes = ['grid', 'point cloud', 'off']


# =====================================================================
# 1. SliderAndTextbox Widget (exact implementation from gcs_python)
# =====================================================================
class SliderAndTextbox(QtWidgets.QWidget):
    def __init__(self, label, min_val, max_val, init_val, resolution=0.01):
        super(SliderAndTextbox, self).__init__()
        self.setLocale(QtCore.QLocale.c())
        self.resolution = resolution

        self.slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.slider.setMinimum(int(round(min_val / resolution)))
        self.slider.setMaximum(int(round(max_val / resolution)))
        self.slider.setValue(int(round(init_val / resolution)))
        self.slider.valueChanged.connect(self.handleSliderValueChange)

        self.numbox = QtWidgets.QDoubleSpinBox()
        self.numbox.setMinimum(min_val)
        self.numbox.setMaximum(max_val)
        self.numbox.setValue(init_val)
        dec = -int(math.floor(math.log10(resolution))) if resolution < 1.0 else 0
        self.numbox.setDecimals(max(0, dec))
        self.numbox.setSingleStep(resolution)
        self.numbox.setKeyboardTracking(False)
        self.numbox.valueChanged.connect(self.handleNumboxValueChange)

        self.label = QtWidgets.QLabel()
        self.label.setText(label)
        self.label.setMinimumHeight(18)
        self.label.setStyleSheet("font-weight: bold; color: #111111; font-size: 11px;")

        self.slider.setMinimumHeight(24)
        self.numbox.setMinimumHeight(24)
        self.setMinimumHeight(48)

        vlayout = QtWidgets.QVBoxLayout(self)
        vlayout.setContentsMargins(0, 2, 0, 2)
        vlayout.setSpacing(2)

        layout = QtWidgets.QHBoxLayout()
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.slider)
        layout.addWidget(self.numbox)

        vlayout.addWidget(self.label)
        vlayout.addLayout(layout)

        self.valueChanged = self.numbox.valueChanged

    @property
    def val(self):
        return self.numbox.value()

    @QtCore.pyqtSlot(int)
    def handleSliderValueChange(self, value):
        self.numbox.setValue(value * self.resolution)

    @QtCore.pyqtSlot(float)
    def handleNumboxValueChange(self, value):
        if value < self.numbox.minimum():
            self.numbox.setValue(self.numbox.minimum())
        elif value > self.numbox.maximum():
            self.numbox.setValue(self.numbox.maximum())
        self.slider.setValue(int(round(self.numbox.value() / self.resolution)))

    def setValue(self, val):
        self.numbox.setValue(val)


# =====================================================================
# Helper Parameters I/O (exact gcs_python style)
# =====================================================================
def save_params(params):
    with open(filename, 'w', encoding='utf-8') as file:
        json.dump(params, file, indent=2)


def save_fit_record(params, image_path):
    """Save one GCS fit beside its downloaded image, without replacing older fits."""
    from pathlib import Path
    from cme.download_output import OUTPUT_ROOT

    output_root = OUTPUT_ROOT.resolve()
    image = Path(image_path).resolve() if image_path else None
    if image is not None and image.is_file() and output_root in image.parents:
        folder = image.parent
    else:
        folder = Path(create_download_folder('gcs_params'))

    stamp = datetime.now(timezone.utc).strftime('%Y-%m-%d_%H-%M-%S_%f')
    record = {
        'saved_at_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'image_path': str(image) if image is not None else None,
        'image_time_utc': (extract_timestamp_from_filename(image.name).isoformat()
                           if image is not None and extract_timestamp_from_filename(image.name) else None),
        'gcs_parameters': params,
    }
    for suffix in range(10000):
        name = f'gcs_params_{stamp}' + (f'_{suffix}' if suffix else '') + '.json'
        path = folder / name
        try:
            with path.open('x', encoding='utf-8') as handle:
                json.dump(record, handle, ensure_ascii=False, indent=2)
                handle.write('\n')
            return str(path)
        except FileExistsError:
            continue
    raise FileExistsError('Could not allocate a new GCS parameter file')


def load_params():
    if os.path.exists(filename):
        try:
            with open(filename) as file:
                return json.load(file)
        except Exception:
            pass
    # default values matching gcs_python
    return {
        'half_angle': 25.0,
        'height': 6.0,
        'kappa': 0.28,
        'lat': 0.0,
        'lon': 0.0,
        'tilt': 0.0
    }


# =====================================================================
# 2. Date & Time Image Selector Dialog (Local Filter & Online Helioviewer)
# =====================================================================
class DateTimeSelectorDialog(QtWidgets.QDialog):
    def __init__(self, parent_gui, all_image_files: List[str], current_image_path: str = ""):
        super().__init__(parent_gui)
        self.setLocale(QtCore.QLocale.c())
        self.parent_gui = parent_gui
        self.all_image_files = all_image_files
        self.current_image_path = current_image_path
        self.filtered_records = []

        self.setWindowTitle("Select / Fetch Image by Date & Time")
        self.resize(780, 560)
        self.setModal(True)
        self.setStyleSheet("""
            QDialog { background-color: #F8FAFC; }
            QLabel { color: #1E293B; font-size: 11px; }
            QDateTimeEdit { background: #FFFFFF; color: #1E293B; border: 1px solid #94A3B8; border-radius: 4px; padding: 4px 6px; font-weight: bold; font-size: 11px; }
            QPushButton { background-color: #E2E8F0; color: #1E293B; border: 1px solid #CBD5E1; border-radius: 4px; padding: 6px 12px; font-weight: bold; font-size: 11px; }
            QPushButton:hover { background-color: #CBD5E1; }
            QTableWidget { background-color: #FFFFFF; color: #1E293B; gridline-color: #E2E8F0; border: 1px solid #CBD5E1; border-radius: 4px; }
            QHeaderView::section { background-color: #F1F5F9; color: #334155; font-weight: bold; padding: 4px; border: 1px solid #E2E8F0; }
            QGroupBox { font-weight: bold; border: 1px solid #CBD5E1; border-radius: 4px; margin-top: 8px; padding-top: 12px; }
            QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 4px; color: #0369A1; }
        """)

        main_layout = QtWidgets.QVBoxLayout(self)
        main_layout.setContentsMargins(12, 12, 12, 12)
        main_layout.setSpacing(10)

        # Parse timestamps of local records
        self.records = []
        dts = []
        for f in self.all_image_files:
            fn = os.path.basename(f)
            dt = extract_timestamp_from_filename(fn)
            if dt is None:
                try:
                    dt = datetime.fromtimestamp(os.path.getmtime(f))
                except Exception:
                    dt = datetime(2020, 1, 1, 0, 0, 0)
            dts.append(dt)
            sz_str = f"{os.path.getsize(f) // 1024} KB" if os.path.exists(f) else "N/A"
            self.records.append({'path': f, 'name': fn, 'dt': dt, 'size': sz_str})

        if dts:
            self.min_dt = min(dts)
            self.max_dt = max(dts)
        else:
            self.min_dt = datetime(2010, 1, 1, 0, 0, 0)
            self.max_dt = datetime.now()

        # Tabs
        self.tabs = QtWidgets.QTabWidget()
        self.tab_local = QtWidgets.QWidget()
        self.tab_online = QtWidgets.QWidget()
        self.tabs.addTab(self.tab_local, "Local Dataset (Date Range)")
        self.tabs.addTab(self.tab_online, "Helioviewer Online (Custom Date/Time)")

        self._setup_local_tab()
        self._setup_online_tab()
        main_layout.addWidget(self.tabs)

        # Bottom buttons
        btn_box = QtWidgets.QHBoxLayout()
        btn_box.addStretch(1)
        b_close = QtWidgets.QPushButton("Close")
        b_close.clicked.connect(self.reject)
        btn_box.addWidget(b_close)
        main_layout.addLayout(btn_box)

    def _setup_local_tab(self):
        layout = QtWidgets.QVBoxLayout(self.tab_local)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(8)

        # Date Range Controls
        gb_filter = QtWidgets.QGroupBox("Select Date and Time Range")
        gb_layout = QtWidgets.QVBoxLayout(gb_filter)
        gb_layout.setSpacing(6)

        dt_row = QtWidgets.QHBoxLayout()
        dt_row.addWidget(QtWidgets.QLabel("Start Date/Time (UTC):"))
        self.dt_start = QtWidgets.QDateTimeEdit(_utc_qdatetime(self.min_dt))
        self.dt_start.setLocale(QtCore.QLocale.c())
        self.dt_start.setKeyboardTracking(False)
        self.dt_start.setTimeSpec(QtCore.Qt.UTC)
        self.dt_start.setCalendarPopup(True)
        self.dt_start.setDisplayFormat("yyyy-MM-dd HH:mm:ss")
        self.dt_start.dateTimeChanged.connect(self._apply_local_filter)
        dt_row.addWidget(self.dt_start)

        dt_row.addWidget(QtWidgets.QLabel("End Date/Time (UTC):"))
        self.dt_end = QtWidgets.QDateTimeEdit(_utc_qdatetime(self.max_dt))
        self.dt_end.setLocale(QtCore.QLocale.c())
        self.dt_end.setKeyboardTracking(False)
        self.dt_end.setTimeSpec(QtCore.Qt.UTC)
        self.dt_end.setCalendarPopup(True)
        self.dt_end.setDisplayFormat("yyyy-MM-dd HH:mm:ss")
        self.dt_end.dateTimeChanged.connect(self._apply_local_filter)
        dt_row.addWidget(self.dt_end)

        gb_layout.addLayout(dt_row)

        # Quick Presets
        preset_row = QtWidgets.QHBoxLayout()
        preset_row.addWidget(QtWidgets.QLabel("Quick Presets:"))

        b_all = QtWidgets.QPushButton("Show All")
        b_all.clicked.connect(lambda: self._set_local_range(self.min_dt, self.max_dt))
        preset_row.addWidget(b_all)

        b_2024 = QtWidgets.QPushButton("Year 2024")
        b_2024.clicked.connect(lambda: self._set_local_range(datetime(2024, 1, 1), datetime(2024, 12, 31, 23, 59, 59)))
        preset_row.addWidget(b_2024)

        b_2022 = QtWidgets.QPushButton("Year 2022")
        b_2022.clicked.connect(lambda: self._set_local_range(datetime(2022, 1, 1), datetime(2022, 12, 31, 23, 59, 59)))
        preset_row.addWidget(b_2022)

        b_2021 = QtWidgets.QPushButton("Year 2021")
        b_2021.clicked.connect(lambda: self._set_local_range(datetime(2021, 1, 1), datetime(2021, 12, 31, 23, 59, 59)))
        preset_row.addWidget(b_2021)

        b_2014 = QtWidgets.QPushButton("Year 2014")
        b_2014.clicked.connect(lambda: self._set_local_range(datetime(2014, 1, 1), datetime(2014, 12, 31, 23, 59, 59)))
        preset_row.addWidget(b_2014)

        preset_row.addStretch(1)
        gb_layout.addLayout(preset_row)
        layout.addWidget(gb_filter)

        # Table of filtered images
        self.table_local = QtWidgets.QTableWidget()
        self.table_local.setColumnCount(3)
        self.table_local.setHorizontalHeaderLabels(["UTC Timestamp", "Filename", "File Size"])
        self.table_local.horizontalHeader().setSectionResizeMode(0, QtWidgets.QHeaderView.ResizeToContents)
        self.table_local.horizontalHeader().setSectionResizeMode(1, QtWidgets.QHeaderView.Stretch)
        self.table_local.horizontalHeader().setSectionResizeMode(2, QtWidgets.QHeaderView.ResizeToContents)
        self.table_local.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.table_local.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
        self.table_local.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.table_local.itemDoubleClicked.connect(self._load_selected_local)
        layout.addWidget(self.table_local)

        # Status & Action buttons
        self.lbl_local_status = QtWidgets.QLabel()
        layout.addWidget(self.lbl_local_status)

        act_row = QtWidgets.QHBoxLayout()
        b_load = QtWidgets.QPushButton("Select and Load Highlighted Image")
        b_load.setStyleSheet("background-color: #0284C7; color: white; font-weight: bold; padding: 6px 14px;")
        b_load.clicked.connect(self._load_selected_local)
        act_row.addWidget(b_load)

        b_apply_nav = QtWidgets.QPushButton("Apply Filter to Main View (Prev / Next)")
        b_apply_nav.setStyleSheet("background-color: #059669; color: white; font-weight: bold; padding: 6px 14px;")
        b_apply_nav.clicked.connect(self._apply_filter_to_main)
        act_row.addWidget(b_apply_nav)

        b_reset_all = QtWidgets.QPushButton("Reset / Show All in Main View")
        b_reset_all.clicked.connect(self._reset_main_filter)
        act_row.addWidget(b_reset_all)

        act_row.addStretch(1)
        layout.addLayout(act_row)

        self._apply_local_filter()

    def _set_local_range(self, start_dt, end_dt):
        self.dt_start.blockSignals(True)
        self.dt_end.blockSignals(True)
        self.dt_start.setDateTime(_utc_qdatetime(start_dt))
        self.dt_end.setDateTime(_utc_qdatetime(end_dt))
        self.dt_start.blockSignals(False)
        self.dt_end.blockSignals(False)
        self._apply_local_filter()

    def _apply_local_filter(self):
        s_dt = self.dt_start.dateTime().toPyDateTime()
        e_dt = self.dt_end.dateTime().toPyDateTime()

        self.filtered_records = [r for r in self.records if s_dt <= r['dt'] <= e_dt]
        self.table_local.setRowCount(len(self.filtered_records))

        selected_row = -1
        for row, r in enumerate(self.filtered_records):
            time_item = QtWidgets.QTableWidgetItem(r['dt'].strftime('%Y-%m-%d %H:%M:%S'))
            name_item = QtWidgets.QTableWidgetItem(r['name'])
            size_item = QtWidgets.QTableWidgetItem(r['size'])

            self.table_local.setItem(row, 0, time_item)
            self.table_local.setItem(row, 1, name_item)
            self.table_local.setItem(row, 2, size_item)

            if r['path'] == self.current_image_path:
                selected_row = row

        if selected_row >= 0:
            self.table_local.selectRow(selected_row)
        elif len(self.filtered_records) > 0:
            self.table_local.selectRow(0)

        self.lbl_local_status.setText(
            f"Found {len(self.filtered_records)} of {len(self.records)} images between "
            f"{s_dt.strftime('%Y-%m-%d %H:%M')} and {e_dt.strftime('%Y-%m-%d %H:%M')}"
        )

    def _load_selected_local(self):
        curr_row = self.table_local.currentRow()
        if 0 <= curr_row < len(self.filtered_records):
            path = self.filtered_records[curr_row]['path']
            self.parent_gui._load_and_display(path)
            if path in self.parent_gui._image_files:
                self.parent_gui._current_file_idx = self.parent_gui._image_files.index(path)
            self.accept()

    def _apply_filter_to_main(self):
        if not self.filtered_records:
            QMessageBox.warning(self, "No Images", "No images match the selected date range.")
            return
        filtered_paths = [r['path'] for r in self.filtered_records]
        self.parent_gui._image_files = filtered_paths
        self.parent_gui._load_image_idx(0)
        self.accept()

    def _reset_main_filter(self):
        self.parent_gui._image_files = list(self.parent_gui._all_image_files)
        if self.parent_gui._image_files:
            self.parent_gui._load_image_idx(0)
        self.accept()

    def _setup_online_tab(self):
        layout = QtWidgets.QVBoxLayout(self.tab_online)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(10)

        gb_online = QtWidgets.QGroupBox("Query Helioviewer Coronal Image Pair")
        gb_layout = QtWidgets.QVBoxLayout(gb_online)
        gb_layout.setSpacing(8)

        # Mode Selection
        mode_box = QtWidgets.QHBoxLayout()
        self.rb_single = QtWidgets.QRadioButton("Single Image Pair (Closest Time)")
        self.rb_single.setChecked(True)
        self.rb_single.toggled.connect(self._toggle_online_mode)
        self.rb_sequence = QtWidgets.QRadioButton("Time-Series Sequence (Date/Time Range)")
        self.rb_sequence.toggled.connect(self._toggle_online_mode)
        mode_box.addWidget(self.rb_single)
        mode_box.addWidget(self.rb_sequence)
        mode_box.addStretch(1)
        gb_layout.addLayout(mode_box)

        # Target / Start DateTime
        dt_box = QtWidgets.QHBoxLayout()
        self.lbl_dt_target = QtWidgets.QLabel("Target UTC Date and Time:")
        dt_box.addWidget(self.lbl_dt_target)

        initial_dt = datetime.now(timezone.utc)
        curr_dt = extract_timestamp_from_filename(os.path.basename(self.current_image_path))
        if curr_dt:
            initial_dt = curr_dt

        self.dt_online = QtWidgets.QDateTimeEdit(_utc_qdatetime(initial_dt))
        self.dt_online.setLocale(QtCore.QLocale.c())
        self.dt_online.setKeyboardTracking(False)
        self.dt_online.setTimeSpec(QtCore.Qt.UTC)
        self.dt_online.setCalendarPopup(True)
        self.dt_online.setDisplayFormat("yyyy-MM-dd HH:mm:ss")
        dt_box.addWidget(self.dt_online)

        self.lbl_dt_end = QtWidgets.QLabel("End UTC Date and Time:")
        self.lbl_dt_end.setVisible(False)
        dt_box.addWidget(self.lbl_dt_end)

        self.dt_online_end = QtWidgets.QDateTimeEdit(_utc_qdatetime(initial_dt + timedelta(hours=2)))
        self.dt_online_end.setLocale(QtCore.QLocale.c())
        self.dt_online_end.setKeyboardTracking(False)
        self.dt_online_end.setTimeSpec(QtCore.Qt.UTC)
        self.dt_online_end.setCalendarPopup(True)
        self.dt_online_end.setDisplayFormat("yyyy-MM-dd HH:mm:ss")
        self.dt_online_end.setVisible(False)
        dt_box.addWidget(self.dt_online_end)

        gb_layout.addLayout(dt_box)

        # Sequence settings (interval & count)
        self.seq_box = QtWidgets.QHBoxLayout()
        self.seq_box.addWidget(QtWidgets.QLabel("Interval:"))
        self.sb_interval = QtWidgets.QSpinBox()
        self.sb_interval.setRange(1, 1000000)
        self.sb_interval.setValue(30)
        self.sb_interval.setKeyboardTracking(False)
        self.seq_box.addWidget(self.sb_interval)
        self.cb_interval = QtWidgets.QComboBox()
        self.cb_interval.addItems(list(INTERVAL_SECONDS))
        self.cb_interval.setCurrentText('minutes')
        self.seq_box.addWidget(self.cb_interval)

        self.seq_box.addWidget(QtWidgets.QLabel("Max Frames:"))
        self.sb_max_frames = QtWidgets.QSpinBox()
        self.sb_max_frames.setRange(1, 100000)
        self.sb_max_frames.setValue(1000)
        self.seq_box.addWidget(self.sb_max_frames)
        self.seq_box.addStretch(1)

        self.seq_container = QtWidgets.QWidget()
        self.seq_container.setLayout(self.seq_box)
        self.seq_container.setVisible(False)
        gb_layout.addWidget(self.seq_container)

        # Quick Adjust Buttons
        adj_box = QtWidgets.QHBoxLayout()
        adj_box.addWidget(QtWidgets.QLabel("Adjust Time:"))

        b_now = QtWidgets.QPushButton("Now (Real-Time)")
        b_now.clicked.connect(lambda: self.dt_online.setDateTime(_utc_qdatetime(datetime.now(timezone.utc))))
        adj_box.addWidget(b_now)

        b_sub1h = QtWidgets.QPushButton("-1 Hour")
        b_sub1h.clicked.connect(lambda: self.dt_online.setDateTime(self.dt_online.dateTime().addSecs(-3600)))
        adj_box.addWidget(b_sub1h)

        b_add1h = QtWidgets.QPushButton("+1 Hour")
        b_add1h.clicked.connect(lambda: self.dt_online.setDateTime(self.dt_online.dateTime().addSecs(3600)))
        adj_box.addWidget(b_add1h)

        b_sub1d = QtWidgets.QPushButton("-1 Day")
        b_sub1d.clicked.connect(lambda: self.dt_online.setDateTime(self.dt_online.dateTime().addDays(-1)))
        adj_box.addWidget(b_sub1d)

        b_add1d = QtWidgets.QPushButton("+1 Day")
        b_add1d.clicked.connect(lambda: self.dt_online.setDateTime(self.dt_online.dateTime().addDays(1)))
        adj_box.addWidget(b_add1d)

        adj_box.addStretch(1)
        gb_layout.addLayout(adj_box)

        # Scientific Event Presets
        ev_box = QtWidgets.QHBoxLayout()
        ev_box.addWidget(QtWidgets.QLabel("Event Presets:"))

        b_ev1 = QtWidgets.QPushButton("2014-06-27 00:24 (Fast CME)")
        b_ev1.clicked.connect(lambda: self.dt_online.setDateTime(_utc_qdatetime(datetime(2014, 6, 27, 0, 24, 0))))
        ev_box.addWidget(b_ev1)

        b_ev2 = QtWidgets.QPushButton("2021-10-28 15:35 (Halloween X-Flare)")
        b_ev2.clicked.connect(lambda: self.dt_online.setDateTime(_utc_qdatetime(datetime(2021, 10, 28, 15, 35, 0))))
        ev_box.addWidget(b_ev2)

        b_ev3 = QtWidgets.QPushButton("2024-05-11 08:38 (Superstorm CME)")
        b_ev3.clicked.connect(lambda: self.dt_online.setDateTime(_utc_qdatetime(datetime(2024, 5, 11, 8, 38, 0))))
        ev_box.addWidget(b_ev3)

        ev_box.addStretch(1)
        gb_layout.addLayout(ev_box)

        layout.addWidget(gb_online)

        # Status & Info
        info_box = QtWidgets.QVBoxLayout()
        lbl_info = QtWidgets.QLabel(
            "Instruments Queried:\n"
            "• STEREO Ahead COR2 (sourceId=29, FOV: ±15 R☉)\n"
            "• SOHO LASCO C2 (sourceId=4, FOV: ±6.4 R☉)\n"
            "Images are automatically composited to 512x512 with accurate solar radius calibrations."
        )
        lbl_info.setStyleSheet("color: #475569; font-size: 11px; background: #F1F5F9; padding: 8px; border-radius: 4px;")
        info_box.addWidget(lbl_info)

        self.progress_bar = QtWidgets.QProgressBar()
        self.progress_bar.setVisible(False)
        info_box.addWidget(self.progress_bar)

        self.lbl_online_status = QtWidgets.QLabel("Ready.")
        self.lbl_online_status.setStyleSheet("font-weight: bold; color: #0284C7;")
        info_box.addWidget(self.lbl_online_status)

        layout.addLayout(info_box)

        # Fetch button
        b_fetch = QtWidgets.QPushButton("Fetch Image(s) from Helioviewer")
        b_fetch.setStyleSheet("background-color: #0284C7; color: white; font-weight: bold; font-size: 12px; padding: 10px;")
        b_fetch.clicked.connect(self._do_online_fetch)
        self.btn_fetch_online = b_fetch
        layout.addWidget(b_fetch)

        layout.addStretch(1)

    def _toggle_online_mode(self):
        is_seq = self.rb_sequence.isChecked()
        self.lbl_dt_target.setText("Start UTC Date and Time:" if is_seq else "Target UTC Date and Time:")
        self.lbl_dt_end.setVisible(is_seq)
        self.dt_online_end.setVisible(is_seq)
        self.seq_container.setVisible(is_seq)

    def _do_online_fetch(self):
        self.btn_fetch_online.setEnabled(False)
        self.progress_bar.setVisible(True)
        QtWidgets.QApplication.processEvents()

        try:
            if self.rb_single.isChecked():
                target_dt = self.dt_online.dateTime().toPyDateTime()
                self.lbl_online_status.setText(f"Querying Helioviewer for {target_dt.strftime('%Y-%m-%d %H:%M:%S')}...")
                self.progress_bar.setRange(0, 0)
                QtWidgets.QApplication.processEvents()

                save_path = self.parent_gui.fetch_helioviewer_datetime(target_dt, notify=False)
                self.lbl_online_status.setText("Successfully downloaded and loaded image pair!")
                QMessageBox.information(
                    self, "Download Complete",
                    f"Successfully fetched and loaded Helioviewer coronagraph pair for {target_dt.strftime('%Y-%m-%d %H:%M:%S')} UTC!\nSaved to: {os.path.dirname(save_path)}"
                )
                self.accept()
            else:
                start_dt = self.dt_online.dateTime().toPyDateTime()
                end_dt = self.dt_online_end.dateTime().toPyDateTime()
                try:
                    if end_dt > datetime.utcnow():
                        raise ValueError('End must not be in the future (UTC).')
                    step_seconds = self.sb_interval.value() * INTERVAL_SECONDS[self.cb_interval.currentText()]
                    timestamps = download_times(start_dt, end_dt, step_seconds, self.sb_max_frames.value())
                except ValueError as exc:
                    QMessageBox.warning(self, 'Invalid Range', str(exc))
                    return

                self.progress_bar.setRange(0, len(timestamps))
                output_dir = DownloadRun('gcs')
                fetched_paths = []
                for idx, ts in enumerate(timestamps):
                    self.lbl_online_status.setText(f"Fetching frame {idx+1}/{len(timestamps)}: {ts.strftime('%Y-%m-%d %H:%M')}...")
                    self.progress_bar.setValue(idx)
                    QtWidgets.QApplication.processEvents()
                    try:
                        p = self.parent_gui.fetch_helioviewer_datetime(ts, notify=False, output_dir=output_dir)
                        fetched_paths.append(p)
                    except Exception as fe:
                        print(f"Frame error: {fe}")

                self.progress_bar.setValue(len(timestamps))
                if fetched_paths:
                    self.lbl_online_status.setText(f"Downloaded {len(fetched_paths)} frames successfully!")
                    self.parent_gui._image_files = fetched_paths
                    self.parent_gui._load_image_idx(0)
                    QMessageBox.information(
                        self, "Sequence Downloaded",
                        f"Successfully downloaded {len(fetched_paths)} frames from Helioviewer!\n"
                        f"The GUI is now loaded with this time-series sequence. Use Prev / Next to step through.\nSaved to:\n" + "\n".join(output_dir.folders.values())
                    )
                    self.accept()
                else:
                    QMessageBox.warning(self, "Fetch Error", "Failed to fetch frames from Helioviewer.")

        except Exception as e:
            self.lbl_online_status.setText(f"Error: {e}")
            QMessageBox.warning(self, "Helioviewer Error", f"Failed to fetch from Helioviewer:\n{e}")
        finally:
            self.btn_fetch_online.setEnabled(True)
            self.progress_bar.setVisible(False)


# =====================================================================
# 3. Main GCSGui Window (exact layout & structure of gcs_python)
# =====================================================================
class GCSGui(QtWidgets.QMainWindow):
    def __init__(self, data_dir=os.path.join(ROOT, "data/test"), spacecraft: List[str] = None):
        super().__init__()
        self.setLocale(QtCore.QLocale.c())
        if spacecraft is None:
            spacecraft = ['STA', 'SOHO']
        self._spacecraft = spacecraft
        self._data_dir = data_dir
        self.setWindowTitle("GCS Model Fitting Tool (gcs_python)")
        self.resize(1280, 750)

        # Core GCS engine & AI pipeline
        self.gcs_model = GCSModel()
        self.gcs_engine = GCSAutomation(stereo_lon=65.0, lasco_lon=0.0)
        self.pipeline = CMEAutomationPipeline(enable_gcs=True)

        self._all_image_files = []
        self._image_files = []
        self._current_file_idx = 0
        self._current_image_path = ""
        self._raw_img = None
        self._pred_mask = None
        self._images_data = []

        self._root = QtWidgets.QWidget()
        self.setCentralWidget(self._root)
        self._mainlayout = QtWidgets.QHBoxLayout(self._root)
        self._mainlayout.setContentsMargins(6, 6, 6, 6)
        self._mainlayout.setSpacing(10)

        # Matplotlib Figure & Canvas (left/center, occupies main area)
        self._figure = Figure(figsize=(9, 6), facecolor="#EFEFEF")
        self.canvas = FigureCanvas(self._figure)
        self._mainlayout.addWidget(self.canvas, stretch=1)
        self.addToolBar(NavigationToolbar(self.canvas, self))
        self._current_draw_mode = 'grid'

        # Right side controls panel wrapped in QScrollArea
        self._control_panel = QtWidgets.QWidget()
        self._control_panel.setStyleSheet("""
            QLabel { color: #111111; font-size: 11px; }
            QDoubleSpinBox { color: #111111; background-color: #FFFFFF; border: 1px solid #B0BEC5; border-radius: 3px; padding: 2px 4px; font-weight: bold; }
            QPushButton { color: #111111; background-color: #E2E8F0; border: 1px solid #CBD5E1; border-radius: 4px; padding: 5px 10px; font-weight: bold; font-size: 11px; }
            QPushButton:hover { background-color: #CBD5E1; }
            QComboBox { color: #111111; background-color: #FFFFFF; border: 1px solid #B0BEC5; border-radius: 3px; padding: 3px 6px; font-weight: bold; }
            QComboBox QAbstractItemView { color: #111111; background-color: #FFFFFF; selection-background-color: #00ADB5; }
            QCheckBox { color: #111111; font-weight: bold; font-size: 11px; }
        """)
        self._control_layout = QtWidgets.QVBoxLayout(self._control_panel)
        self._control_layout.setContentsMargins(8, 8, 8, 8)
        self._control_layout.setSpacing(6)

        self.create_widgets()

        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFixedWidth(350)
        scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        scroll.setWidget(self._control_panel)
        self._mainlayout.addWidget(scroll, stretch=0)

        # Load file list and first plot
        self._scan_dataset()
        if self._image_files:
            self._load_image_idx(0)

    def create_widgets(self):
        params = load_params()
        layout = self._control_layout

        # Exact sliders matching gcs_python:
        self._s_half_angle = SliderAndTextbox('Half angle, \u03B1 [°]', 0.0, 90.0, params['half_angle'], resolution=0.5)
        self._s_height = SliderAndTextbox('Apex Height, R_apex [Rs]', 0.0, 30.0, params['height'], resolution=0.1)
        self._s_kappa = SliderAndTextbox('Aspect Ratio, \u03BA', 0.01, 0.9, params['kappa'], resolution=0.01)
        self._s_lat = SliderAndTextbox('Heliographic Latitude, \u03B8 [°]', -90.0, 90.0, params['lat'], resolution=0.5)
        self._s_lon = SliderAndTextbox('Stonyhurst Longitude, \u03C6 [°]', -180.0, 180.0, params['lon'], resolution=0.5)
        self._s_tilt = SliderAndTextbox('Tilt angle, \u03B3 [°]', -90.0, 90.0, params['tilt'], resolution=0.5)

        sliders = [
            self._s_half_angle, self._s_height, self._s_kappa,
            self._s_lat, self._s_lon, self._s_tilt
        ]

        for slider in sliders:
            slider.label.setStyleSheet("font-weight: bold; color: #222; font-size: 11px;")
            layout.addWidget(slider)
            slider.valueChanged.connect(self.plot_mesh)

        # Display mode combobox (gcs_python: ['grid', 'point cloud', 'off'])
        cb_mode_label = QLabel('Display mode')
        cb_mode_label.setStyleSheet("font-weight: bold; color: #222; margin-top: 4px;")
        layout.addWidget(cb_mode_label)
        self._cb_mode = QComboBox()
        for mode in draw_modes:
            self._cb_mode.addItem(mode)
        self._cb_mode.setCurrentIndex(0)  # default: 'grid'
        layout.addWidget(self._cb_mode)
        self._cb_mode.currentIndexChanged.connect(self.plot_mesh)

        # Label for apex cross-section radius (gcs_python)
        self._l_radius = QLabel()
        self._l_radius.setStyleSheet("font-weight: bold; color: #111; margin-top: 4px; margin-bottom: 4px;")
        layout.addWidget(self._l_radius)

        self.b_save = QtWidgets.QPushButton('Save GCS Parameters')
        self.b_save.setToolTip('Save the six current GCS values to output_results')
        self.b_save.clicked.connect(self.save)
        layout.addWidget(self.b_save)

        # Separator line
        sep = QtWidgets.QFrame()
        sep.setFrameShape(QtWidgets.QFrame.HLine)
        sep.setFrameShadow(QtWidgets.QFrame.Sunken)
        layout.addWidget(sep)

        # -------------------------------------------------------------
        # Integrated AI & Space Weather Extensions
        # -------------------------------------------------------------
        # AI Auto-Fit GCS
        self.b_autofit = QtWidgets.QPushButton('Auto-Fit GCS (AI)')
        self.b_autofit.setStyleSheet("background-color: #008891; color: white; font-weight: bold; padding: 6px;")
        self.b_autofit.clicked.connect(self.run_autofit)
        layout.addWidget(self.b_autofit)


        # AI CME Mask Checkbox
        self.chk_mask = QCheckBox("Show U-Net Mask Overlay")
        self.chk_mask.setChecked(False)
        self.chk_mask.setStyleSheet("color: #333; font-weight: bold;")
        self.chk_mask.stateChanged.connect(self.plot_mesh)
        layout.addWidget(self.chk_mask)

        # Space Weather Hazard label
        self.l_hazard = QLabel("Earth Hazard: N/A")
        self.l_hazard.setStyleSheet("color: #007ACC; font-weight: bold;")
        layout.addWidget(self.l_hazard)

        # Image navigation
        lbl_nav = QLabel("Coronagraph Image:")
        lbl_nav.setStyleSheet("font-weight: bold; color: #222; margin-top: 4px;")
        layout.addWidget(lbl_nav)

        self.lbl_timestamp = QLabel("UTC: N/A")
        self.lbl_timestamp.setStyleSheet("font-size: 11px; font-weight: bold; color: #0284C7; margin-bottom: 2px;")
        layout.addWidget(self.lbl_timestamp)

        self.lbl_filter_info = QLabel("")
        self.lbl_filter_info.setStyleSheet("font-size: 10px; color: #64748B;")
        layout.addWidget(self.lbl_filter_info)

        self.lbl_filename = QLabel("")
        self.lbl_filename.setWordWrap(True)
        self.lbl_filename.setStyleSheet("font-size: 10px; color: #555;")
        layout.addWidget(self.lbl_filename)

        nav_box = QtWidgets.QHBoxLayout()
        b_prev = QtWidgets.QPushButton("◀ Prev")
        b_prev.clicked.connect(self.prev_image)
        b_next = QtWidgets.QPushButton("Next ▶")
        b_next.clicked.connect(self.next_image)
        nav_box.addWidget(b_prev)
        nav_box.addWidget(b_next)
        layout.addLayout(nav_box)

        # Date & Time Selection / Filter Button
        self.b_date_picker = QtWidgets.QPushButton("Select by Date and Time...")
        self.b_date_picker.setStyleSheet("background-color: #E0F2FE; color: #0369A1; font-weight: bold; padding: 6px; border: 1px solid #7DD3FC;")
        self.b_date_picker.clicked.connect(self.open_datetime_dialog)
        layout.addWidget(self.b_date_picker)

        b_open = QtWidgets.QPushButton("Open Image File...")
        b_open.clicked.connect(self.open_file_dialog)
        layout.addWidget(b_open)

        self.b_fetch = QtWidgets.QPushButton("Fetch Helioviewer Real-Time")
        self.b_fetch.clicked.connect(self.fetch_helioviewer_realtime)
        layout.addWidget(self.b_fetch)

        layout.addStretch(1)

    # -------------------------------------------------------------
    # Dataset Scanning & Navigation
    # -------------------------------------------------------------
    def _scan_dataset(self):
        if os.path.exists(self._data_dir):
            all_files = sorted(glob.glob(os.path.join(self._data_dir, "*.jpg")) + glob.glob(os.path.join(self._data_dir, "*.png")))
            self._all_image_files = [f for f in all_files if not f.endswith("_mask.png")]
            self._image_files = list(self._all_image_files)
        else:
            self._all_image_files = []
            self._image_files = []

    def _load_image_idx(self, idx):
        if not self._image_files or idx < 0 or idx >= len(self._image_files):
            return
        self._current_file_idx = idx
        self._current_image_path = self._image_files[idx]
        self._load_and_display(self._current_image_path)

    def _load_and_display(self, img_path):
        img_bgr = cv2.imread(img_path)
        if img_bgr is None:
            raise OSError(f'Cannot read image: {img_path}')
        self._current_image_path = img_path
        filename_only = os.path.basename(img_path)
        self.lbl_filename.setText(filename_only[:38] + '...' if len(filename_only) > 38 else filename_only)
        raw_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        left_sq, right_sq = split_to_512_panels(raw_rgb)
        self._images_data = [left_sq, right_sq]
        self._raw_img = np.hstack([left_sq, right_sq])
        self._pred_mask = None
        self._spacecraft = ['STA', 'SOHO']
        timestamp = extract_timestamp_from_filename(filename_only)
        self.lbl_timestamp.setText(f"UTC: {timestamp:%Y-%m-%d %H:%M:%S}" if timestamp else 'UTC: Unknown')
        if self._all_image_files:
            self.lbl_filter_info.setText(f'Image {self._current_file_idx + 1} of {len(self._image_files)}')
        # Axes did not exist on a first download from an empty folder. Build them
        # before auto-fit; a failed or slow fit must never hide a valid image.
        self.make_plot()
        self.canvas.draw()
        QtWidgets.QApplication.processEvents(QtCore.QEventLoop.ExcludeUserInputEvents)
        try:
            if timestamp is not None:
                self.gcs_engine.update_ephemeris(timestamp)
            self.run_autofit()
        except Exception as exc:
            print(f'Auto-fit unavailable for {img_path}: {exc}')
        finally:
            self.make_plot()

    def prev_image(self):
        if self._current_file_idx > 0:
            self._load_image_idx(self._current_file_idx - 1)

    def next_image(self):
        if self._current_file_idx < len(self._image_files) - 1:
            self._load_image_idx(self._current_file_idx + 1)

    def open_file_dialog(self):
        fpath, _ = QFileDialog.getOpenFileName(self, "Open Coronagraph Image", self._data_dir, "Images (*.jpg *.png)")
        if fpath:
            if fpath not in self._all_image_files:
                self._all_image_files.append(fpath)
            if fpath not in self._image_files:
                self._image_files.append(fpath)
            self._current_file_idx = self._image_files.index(fpath)
            self._load_and_display(fpath)

    def open_datetime_dialog(self):
        dlg = DateTimeSelectorDialog(self, self._all_image_files, self._current_image_path)
        dlg.exec_()

    def fetch_helioviewer_datetime(self, target_dt: datetime, notify: bool = True, output_dir=None):
        target_iso = target_dt.strftime('%Y-%m-%dT%H:%M:%SZ')

        # Image API for gcs.bat only. The main GUI does not use these URLs.
        # Primary API is the Helioviewer lines below. A backup API is not wired yet:
        # if these requests fail or return no image, call the backup from this function.
        # 1. Query latest STEREO-A COR2 (sourceId=29) closest to target date
        url_cor2 = f'https://api.helioviewer.org/v2/getClosestImage/?date={target_iso}&sourceId=29'
        req_c2_meta = urllib.request.Request(url_cor2, headers={'User-Agent': 'Mozilla/5.0'})
        meta_cor2 = json.loads(urllib.request.urlopen(req_c2_meta, timeout=15).read())
        date_cor2 = meta_cor2['date']
        date_cor2_iso = date_cor2.replace(' ', 'T') + 'Z'

        # 2. Query synchronized SOHO LASCO C2 (sourceId=4) closest to STEREO date
        url_c2 = f'https://api.helioviewer.org/v2/getClosestImage/?date={date_cor2_iso}&sourceId=4'
        req_lasco_meta = urllib.request.Request(url_c2, headers={'User-Agent': 'Mozilla/5.0'})
        meta_c2 = json.loads(urllib.request.urlopen(req_lasco_meta, timeout=15).read())
        date_c2 = meta_c2['date']
        date_c2_iso = date_c2.replace(' ', 'T') + 'Z'

        # 3. Fetch screenshots at matched physical scale (imageScale=15, 512x512 each)
        p_cor2 = {'date': date_cor2_iso, 'imageScale': '15', 'layers': '[29,1,100]', 'x0': '0', 'y0': '0', 'width': '512', 'height': '512', 'display': 'true'}
        req_cor2 = urllib.request.Request('https://api.helioviewer.org/v2/takeScreenshot/?' + urllib.parse.urlencode(p_cor2), headers={'User-Agent': 'Mozilla/5.0'})
        raw_cor2 = urllib.request.urlopen(req_cor2, timeout=30).read()
        arr_cor2 = cv2.imdecode(np.frombuffer(raw_cor2, np.uint8), cv2.IMREAD_COLOR)

        # 4. Fetch SOHO LASCO C2 screenshot (FOV: ~6.4 Rs, scale=15)
        p_c2 = {'date': date_c2_iso, 'imageScale': '15', 'layers': '[4,1,100]', 'x0': '0', 'y0': '0', 'width': '512', 'height': '512', 'display': 'true'}
        req_c2 = urllib.request.Request('https://api.helioviewer.org/v2/takeScreenshot/?' + urllib.parse.urlencode(p_c2), headers={'User-Agent': 'Mozilla/5.0'})
        raw_c2 = urllib.request.urlopen(req_c2, timeout=30).read()
        arr_c2 = cv2.imdecode(np.frombuffer(raw_c2, np.uint8), cv2.IMREAD_COLOR)

        # 5. Keep the full downloaded frame, resize each panel to 512x512, stack 1024x512
        gray_cor2 = cv2.cvtColor(resize_to_512(arr_cor2), cv2.COLOR_BGR2GRAY)
        gray_c2 = cv2.cvtColor(resize_to_512(arr_c2), cv2.COLOR_BGR2GRAY)
        comp_bgr = stack_512_composite(gray_cor2, gray_c2)

        dt = datetime.strptime(date_cor2, '%Y-%m-%d %H:%M:%S')
        time_str = dt.strftime('%Y%m%d_%H%M%S')
        filename = f'combined_{time_str}_stereo-COR2A_lasco-C2.jpg'

        if isinstance(output_dir, DownloadRun):
            save_dir = output_dir.folder_for(dt)
        else:
            save_dir = output_dir or DownloadRun('gcs').folder_for(dt)
        os.makedirs(save_dir, exist_ok=True)
        save_path = os.path.join(save_dir, filename)
        if not cv2.imwrite(save_path, comp_bgr):
            raise OSError(f'Could not save downloaded image: {save_path}')
        with open(os.path.splitext(save_path)[0] + '.json', 'w', encoding='utf-8') as handle:
            json.dump({'requested_utc': target_iso, 'stereo': meta_cor2, 'lasco': meta_c2,
                       'image_path': save_path}, handle, indent=2)

        if save_path not in self._all_image_files:
            self._all_image_files.append(save_path)
        if save_path not in self._image_files:
            self._image_files.append(save_path)

        self._current_file_idx = self._image_files.index(save_path)
        self._load_and_display(save_path)

        if notify:
            QMessageBox.information(
                self, "Helioviewer Synchronized",
                f"Successfully downloaded Helioviewer pair:\nSTEREO-A COR2: {date_cor2}\nSOHO LASCO C2: {date_c2}\nSaved to: {save_dir}"
            )
        return save_path

    def fetch_helioviewer_realtime(self):
        self.b_fetch.setEnabled(False)
        self.b_fetch.setText("Fetching from Helioviewer...")
        QtWidgets.QApplication.processEvents()

        try:
            now_dt = datetime.now(timezone.utc)
            self.fetch_helioviewer_datetime(now_dt, notify=True)
        except Exception as e:
            QMessageBox.warning(self, "Helioviewer Fetch Failed", f"Could not fetch Helioviewer pair:\n{e}")
        finally:
            self.b_fetch.setEnabled(True)
            self.b_fetch.setText("Fetch Helioviewer Real-Time")

    # -------------------------------------------------------------
    # Plotting & Wireframe Rendering (1:1 Solar Radii Scale like gcs_python)
    # -------------------------------------------------------------
    def make_plot(self):
        if not self._images_data:
            return

        fig = self._figure
        fig.clear()
        spacecraft = self._spacecraft
        spec = GridSpec(ncols=len(spacecraft), nrows=1, figure=fig)

        self._axes = []
        for i, sc in enumerate(spacecraft):
            ax = fig.add_subplot(spec[:, i])
            self._axes.append(ax)

        fig.subplots_adjust(left=0.06, right=0.94, top=0.92, bottom=0.10, wspace=0.12)
        self.plot_mesh()

    def plot_mesh(self):
        if not self._images_data or not hasattr(self, '_axes'):
            return

        half_angle = self._s_half_angle.val
        height = self._s_height.val
        kappa = self._s_kappa.val
        lat = self._s_lat.val
        lon = self._s_lon.val
        tilt = self._s_tilt.val

        # Update GCS model geometry
        self.gcs_model.set_parameters(lon, lat, tilt, half_angle, kappa, height)

        # Update label: Apex cross-section radius (Thernisien / gcs_python)
        ra = (height * kappa) / (1.0 + kappa)
        self._l_radius.setText(f'Apex cross-section radius: {ra:.2f} Rs')

        # Assess Earth hazard
        hazard = self.gcs_engine.assess_earth_hazard({
            'lon': lon, 'lat': lat, 'half_angle': half_angle, 'aspect_ratio': kappa, 'height': height
        })
        self.l_hazard.setText(f"Earth Hazard: {hazard['hazard_level']} (Sep: {hazard['earth_separation_deg']}°)")

        draw_mode = draw_modes[self._cb_mode.currentIndex()]

        # Generate 3D mesh points in Stonyhurst frame
        rings_3d, spine_3d = self.gcs_model.generate_mesh()

        # Determine instrument-specific scales and FOVs
        fname = os.path.basename(self._current_image_path) if self._current_image_path else ""
        _, _, fov_stereo, fov_lasco = get_instrument_scales(fname)

        # Draw each subplot
        for i, (ax, sc) in enumerate(zip(self._axes, self._spacecraft)):
            ax.clear()
            base_img = self._images_data[i].copy()
            h_img = base_img.shape[0]

            if sc == 'STA':
                r_max = fov_stereo
                title = f"STEREO Ahead COR2 (FOV: ±{int(r_max) if r_max == 15.0 else r_max} R☉)"
            else:
                r_max = fov_lasco
                title = f"SOHO LASCO C2 (FOV: ±{r_max} R☉)"

            ax.set_title(title, fontsize=10, fontweight='bold', pad=6)
            extent = [-r_max, r_max, -r_max, r_max]

            # Optional AI Mask overlay (Unified Classes 1 & 2 CME)
            if self.chk_mask.isChecked() and self._pred_mask is not None:
                # self._pred_mask is standard (512, 1024) -> split at 512 for STA (left) and LASCO (right)
                p_h, p_w = self._pred_mask.shape[:2]
                mask_mid = p_w // 2
                mask_half = self._pred_mask[:, :mask_mid] if i == 0 else self._pred_mask[:, mask_mid:]
                mask_sq = mask_half if (mask_half.shape[0] == h_img and mask_half.shape[1] == h_img) else cv2.resize(mask_half, (h_img, h_img), interpolation=cv2.INTER_NEAREST)
                cme_idx = np.isin(mask_sq, [1, 2])
                
                # Suppress central occulter circle (Calibrated: 25 px for STEREO, 44 px for LASCO 2.2 Rs)
                occ_rad = 25 if sc == 'STA' else 44
                Y_g, X_g = np.ogrid[:h_img, :h_img]
                occ_mask = ((X_g - 256.0)**2 + (Y_g - 256.0)**2) <= (occ_rad**2)
                cme_idx[occ_mask] = False

                base_img[cme_idx] = (base_img[cme_idx] * 0.4 + np.array([255, 50, 50]) * 0.6).astype(np.uint8)

            ax.imshow(base_img, extent=extent, origin='upper', interpolation='nearest')
            ax.set_aspect('equal', adjustable='box')
            ax.margins(0)
            ax.set_autoscale_on(False)

            # Coordinate Labels in Solar Radii (R☉)
            ax.set_xlabel('Solar-X [R☉]', fontsize=10, fontweight='bold')
            ax.set_ylabel('Solar-Y [R☉]', fontsize=10, fontweight='bold')

            # On SOHO (right plot), place Y labels on right side (exact gcs_python style)
            if i == len(self._spacecraft) - 1:
                ax.yaxis.tick_right()
                ax.yaxis.set_label_position('right')

            # Draw Solar Photosphere Disk (R = 1.0 R☉)
            import matplotlib.patches as patches
            sun_disk = patches.Circle((0, 0), 1.0, color='white', fill=False, linestyle='--', linewidth=1.0)
            ax.add_patch(sun_disk)

            # GCS Wireframe / Point Cloud overlay directly in Solar Radii coordinates
            obs_lon = self.gcs_engine.stereo_lon if sc == 'STA' else self.gcs_engine.lasco_lon
            obs_lat = self.gcs_engine.stereo_lat if sc == 'STA' else self.gcs_engine.lasco_lat

            if draw_mode != 'off':
                color_wireframe = '#00FF00' if sc == 'STA' else '#00FFFF'
                color_spine = '#00FFFF' if sc == 'STA' else '#FFFF00'

                if draw_mode == 'grid':
                    # GCS wireframe rings
                    for r3 in rings_3d:
                        r_obs = self.gcs_model.transform_to_observer(r3, obs_lon=obs_lon, obs_lat=obs_lat)
                        # r_obs[:, 0] is Solar West (X in R_sun), r_obs[:, 1] is Solar North (Y in R_sun)
                        ax.plot(np.append(r_obs[:, 0], r_obs[0, 0]), np.append(r_obs[:, 1], r_obs[0, 1]),
                                color=color_wireframe, lw=0.9, alpha=0.9)

                    # 4 longitudinal meridians
                    if len(rings_3d) > 1:
                        num_pts = len(rings_3d[0])
                        for idx in [0, num_pts // 4, num_pts // 2, 3 * num_pts // 4]:
                            meridian_pts = np.array([r[idx] for r in rings_3d])
                            m_obs = self.gcs_model.transform_to_observer(meridian_pts, obs_lon=obs_lon, obs_lat=obs_lat)
                            ax.plot(m_obs[:, 0], m_obs[:, 1], color=color_wireframe, lw=0.9, alpha=0.9)

                    # Central Spine
                    spine_obs = self.gcs_model.transform_to_observer(spine_3d, obs_lon=obs_lon, obs_lat=obs_lat)
                    ax.plot(spine_obs[:, 0], spine_obs[:, 1], color=color_spine, lw=2.0, alpha=1.0)

                elif draw_mode == 'point cloud':
                    for r3 in rings_3d:
                        r_obs = self.gcs_model.transform_to_observer(r3, obs_lon=obs_lon, obs_lat=obs_lat)
                        ax.plot(r_obs[:, 0], r_obs[:, 1], '.', color=color_wireframe, ms=2.5)

            ax.set_title(title, fontsize=11, fontweight='bold', pad=6)
            ax.set_xlim(-r_max, r_max)
            ax.set_ylim(-r_max, r_max)
            ax.grid(True, linestyle=':', alpha=0.35, color='gray')

        self.canvas.draw_idle()

    # -------------------------------------------------------------
    # AI Auto-Fit GCS
    # -------------------------------------------------------------
    def run_autofit(self):
        if not self._current_image_path or not os.path.exists(self._current_image_path):
            return
        self.b_autofit.setEnabled(False)
        self.b_autofit.setText("Fitting...")
        QtWidgets.QApplication.processEvents()

        try:
            params = self.pipeline.process_image(self._current_image_path, save_overlay=False)
            use_halo_final = params.get('gcs_is_halo_mode', False)

            # Update active pred_mask with the selected expert
            try:
                _, pred_mask = self.pipeline.predict_mask(self._current_image_path, use_halo_expert=use_halo_final)
                self._pred_mask = pred_mask
            except Exception:
                pass

            self._s_lon.setValue(params.get('gcs_lon', 0.0))
            self._s_lat.setValue(params.get('gcs_lat', 0.0))
            self._s_tilt.setValue(params.get('gcs_tilt', 0.0))
            self._s_half_angle.setValue(params.get('gcs_half_angle', 25.0))
            self._s_kappa.setValue(params.get('gcs_aspect_ratio', 0.28))
            self._s_height.setValue(params.get('gcs_height', 6.0))
            
            if 'gcs_hazard_level' in params:
                mode_tag = "Full Halo" if use_halo_final else "Limb CME"
                expert_tag = "Halo Expert" if use_halo_final else "Limb Expert"
                self.l_hazard.setText(f"Hazard: {params['gcs_hazard_level']} ({mode_tag}) [{expert_tag}]")
                if params['gcs_hazard_level'] == 'HIGH':
                    self.l_hazard.setStyleSheet("color: #DC2626; font-weight: bold; font-size: 11px;")
                elif params['gcs_hazard_level'] == 'MODERATE':
                    self.l_hazard.setStyleSheet("color: #D97706; font-weight: bold; font-size: 11px;")
                else:
                    self.l_hazard.setStyleSheet("color: #059669; font-weight: bold; font-size: 11px;")
            self.plot_mesh()
        except Exception as e:
            QMessageBox.warning(self, "Auto-Fit Error", f"Error during fitting:\n{e}")
        finally:
            self.b_autofit.setEnabled(True)
            self.b_autofit.setText("Auto-Fit GCS (AI)")

    # -------------------------------------------------------------
    # Save (exact gcs_python style)
    # -------------------------------------------------------------
    def get_params_dict(self):
        return {
            'half_angle': self._s_half_angle.val,
            'height': self._s_height.val,
            'kappa': self._s_kappa.val,
            'lat': self._s_lat.val,
            'lon': self._s_lon.val,
            'tilt': self._s_tilt.val
        }

    def save(self):
        params = self.get_params_dict()
        try:
            saved_path = save_fit_record(params, self._current_image_path)
            save_params(params)
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, 'Save failed', str(exc))
            return
        self.statusBar().showMessage(f'GCS parameters saved: {saved_path}', 10000)
        QMessageBox.information(self, 'GCS parameters saved', f'Saved to:\n{saved_path}')


def main():
    QtCore.QLocale.setDefault(QtCore.QLocale.c())
    qapp = QtWidgets.QApplication(sys.argv)
    # Standard clean system style
    qapp.setStyle("Fusion")
    app = GCSGui()
    app.show()
    sys.exit(qapp.exec_())


if __name__ == '__main__':
    main()
