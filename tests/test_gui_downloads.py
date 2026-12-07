"""Regression checks for custom download ranges and first-image rendering."""
import os
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import tempfile
import unittest
import json
import shutil
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
from PyQt5 import QtCore, QtWidgets

from cme import download_output
from gcs import gcs_gui
from cme import main_cme_gui
from cme import temporal_input


class GuiDownloadTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        QtCore.QLocale.setDefault(QtCore.QLocale('th_TH'))
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        cls.app.setStyle('Fusion')

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix='cme_gui_test_')
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.when = datetime(2025, 11, 11, 11)
        self.path = self.root / 'combined_20251111_110000_d4c2A_temporal.png'
        image = np.full((512, 1024, 3), 80, dtype=np.uint8)
        image[100:200, 600:800] = 180
        temporal_input.save_composite(str(self.path), image)

    def test_custom_range_does_not_silently_truncate(self):
        start = self.when
        times = download_output.download_times(start, start + timedelta(hours=2), 600, 100)
        self.assertEqual(len(times), 13)
        self.assertEqual(times[-1], start + timedelta(hours=2))
        self.assertEqual(download_output.download_times(start, start, 7, 1), [start])
        with self.assertRaises(ValueError):
            download_output.download_times(start, start + timedelta(days=1), 60, 10)
        with self.assertRaises(ValueError):
            download_output.download_times(start, start - timedelta(seconds=1), 60, 10)

    def test_worker_emits_images_before_completion_with_custom_interval(self):
        requested, order, folders = [], [], []
        def fetch(when):
            requested.append(when)
            return np.full((512, 1024, 3), 90, dtype=np.uint8), {
                'lasco_time': when.strftime('%Y-%m-%d %H:%M:%S')}
        with patch.object(download_output, 'OUTPUT_ROOT', self.root / 'outputs'), \
             patch.object(temporal_input, 'fetch_operational_pair', side_effect=fetch):
            for repeat in range(2):
                worker = main_cme_gui.DateRangeDownloadWorker(
                    self.when, self.when + timedelta(seconds=21), interval_seconds=7)
                worker.frame_ready.connect(lambda event: order.append(('frame', event)))
                worker.downloaded.connect(lambda events: order.append(('done', events)))
                worker.run()
                self.assertEqual(order[-1][0], 'done')
                self.assertEqual(len(order[-1][1]), 4)
                self.assertEqual([kind for kind, _ in order[-5:]], ['frame'] * 4 + ['done'])
                folders.append(worker.output_folder)
                for event in order[-1][1]:
                    self.assertTrue(temporal_input.is_temporal_composite(event['path']))
                    self.assertEqual(Path(event['path']).parent, Path(worker.output_folder))
        self.assertNotEqual(folders[0], folders[1])
        self.assertEqual((requested[1] - requested[0]).total_seconds(), 7)

    def test_main_gui_paints_raw_frame_before_analysis_and_uses_arabic_digits(self):
        with patch.object(main_cme_gui, 'CMEAutomationPipeline', return_value=MagicMock()):
            gui = main_cme_gui.TestsGui([])
        self.addCleanup(gui.close)
        with patch.object(gui.pipeline, 'process_image', side_effect=AssertionError('must not fit yet')):
            gui.show_downloaded_frame({'path': str(self.path), 'title': 'downloaded frame'})
        self.assertEqual(len(gui._figure.axes), 2)
        self.assertTrue(all(len(ax.images) == 1 for ax in gui._figure.axes))
        self.assertTrue(gui._download_preview)
        self.assertIsNone(gui._pred_mask)
        for widget in (gui.fetch_start, gui.fetch_end, gui.fetch_interval,
                       gui.fetch_max_frames, gui._s_lon.numbox):
            self.assertFalse(any('\u0e50' <= char <= '\u0e59' for char in widget.text()))
        self.assertEqual(gui.fetch_start.locale().zeroDigit(), '0')
        # A finished download never starts the analysis; the user must press Run.
        gui.download_worker = MagicMock(timestamps=[self.when])
        gui.btn_run.setEnabled(False)
        with patch.object(main_cme_gui.AutoTestWorker, 'start') as worker_start, \
             patch.object(gui, 'start_audit', wraps=gui.start_audit) as start:
            gui.on_observations_downloaded([{'path': str(self.path), 'title': 'frame'}])
            gui.on_download_finished()
            start.assert_not_called()
            worker_start.assert_not_called()
        self.assertTrue(gui.btn_run.isEnabled())
        self.assertIn('Run Automated Audit', gui.lbl_fetch.text())

    def test_panel_titles_show_stereo_and_lasco_times(self):
        self.path.with_suffix('.json').write_text(json.dumps({
            'lasco_time': '2025-11-11 11:00:00',
            'stereo_time': '2025-11-11 10:54:00',
            'stereo_available': True,
        }), encoding='utf-8')
        with patch.object(main_cme_gui, 'CMEAutomationPipeline', return_value=MagicMock()):
            gui = main_cme_gui.TestsGui([])
        self.addCleanup(gui.close)
        gui.show_downloaded_frame({'path': str(self.path), 'title': 'frame'})
        titles = [ax.get_title() for ax in gui._figure.axes]
        self.assertTrue(any('STEREO-A' in title and '2025-11-11' in title and '10:54:00' in title for title in titles))
        self.assertTrue(any('LASCO' in title and '2025-11-11' in title and '11:00:00' in title for title in titles))
        self.assertIn('10:54:00', gui.lbl_current_event.text())
        self.assertIn('11:00:00', gui.lbl_current_event.text())

    def test_side_panel_never_scrolls_sideways(self):
        with patch.object(main_cme_gui, 'CMEAutomationPipeline', return_value=MagicMock()):
            gui = main_cme_gui.TestsGui([])
        self.addCleanup(gui.close)
        gui.resize(1340, 820)
        gui.show()
        long_path = 'G:\\CME_forecasting_final_model\\output_results\\2024-05-10\\gcs_range_14-30-25_123456\\' + 'x' * 80
        gui.lbl_current_event.setText('[1/1] E-quiet_unseen_20191016_220000_quiet_d4c2A_temporal_very_long_name.png')
        gui.lbl_fetch.setText('Saved to: ' + long_path)
        gui.lbl_saved_csv.setText('Saved CSV:\n' + long_path)
        gui.lbl_hazard.setText('Earth Hazard: Moderate - longitude from LASCO only (no CME segmented in STEREO; front/back not determined)')
        QtWidgets.QApplication.processEvents()
        scroll = gui._control_panel.parentWidget().parentWidget()
        self.assertEqual(scroll.horizontalScrollBarPolicy(), QtCore.Qt.ScrollBarAlwaysOff)
        self.assertLessEqual(gui._control_panel.width(), scroll.viewport().width())
        self.assertLessEqual(gui.btn_stop.geometry().right(), gui.btn_stop.parentWidget().width())

    def test_first_gcs_image_survives_ephemeris_failure(self):
        with patch.object(gcs_gui, 'CMEAutomationPipeline', return_value=MagicMock()):
            gui = gcs_gui.GCSGui(data_dir=str(self.root / 'empty'))
        self.addCleanup(gui.close)
        self.assertFalse(hasattr(gui, '_axes'))
        with patch.object(gui.gcs_engine, 'update_ephemeris', side_effect=RuntimeError('offline')):
            gui._load_and_display(str(self.path))
        self.assertEqual(len(gui._figure.axes), 2)
        self.assertTrue(all(len(ax.images) == 1 for ax in gui._figure.axes))
        dialog = gcs_gui.DateTimeSelectorDialog(gui, [], str(self.path))
        self.addCleanup(dialog.close)
        self.assertEqual(dialog.dt_online.locale().zeroDigit(), '0')
        self.assertEqual(dialog.dt_online.dateTime().toPyDateTime(), self.when)
        self.assertEqual(dialog.dt_online_end.dateTime().toPyDateTime(), self.when + timedelta(hours=2))
        self.assertGreater(dialog.sb_max_frames.maximum(), 10)
        dialog.sb_interval.setValue(7)
        dialog.cb_interval.setCurrentText('seconds')
        self.assertEqual(dialog.sb_interval.value() * gcs_gui.INTERVAL_SECONDS[
            dialog.cb_interval.currentText()], 7)

    def test_gcs_save_button_keeps_each_fit_beside_its_image(self):
        output_root = self.root / 'output_results'
        image_dir = output_root / 'gcs_2025-11-11_11-00-00'
        image_dir.mkdir(parents=True)
        image = image_dir / self.path.name
        shutil.copyfile(self.path, image)
        with patch.object(download_output, 'OUTPUT_ROOT', output_root), \
             patch.object(gcs_gui, 'CMEAutomationPipeline', return_value=MagicMock()), \
             patch.object(gcs_gui, 'save_params') as save_last, \
             patch.object(gcs_gui.QMessageBox, 'information'):
            gui = gcs_gui.GCSGui(data_dir=str(self.root / 'empty'))
            self.addCleanup(gui.close)
            gui._current_image_path = str(image)
            gui._s_lon.setValue(12.5)
            gui.b_save.click()
            gui._s_lon.setValue(13.0)
            gui.b_save.click()
            saved = sorted(image_dir.glob('gcs_params_*.json'))
            self.assertEqual(len(saved), 2)
            values = [json.loads(path.read_text(encoding='utf-8')) for path in saved]
            self.assertEqual({value['gcs_parameters']['lon'] for value in values}, {12.5, 13.0})
            self.assertTrue(all(value['image_path'] == str(image) for value in values))
            self.assertTrue(all(value['image_time_utc'] for value in values))
            self.assertEqual(save_last.call_count, 2)

    def test_single_requested_time_accepts_the_nearest_observation(self):
        observed = self.when + timedelta(minutes=5)
        with patch.object(download_output, 'OUTPUT_ROOT', self.root / 'outputs'), \
             patch.object(temporal_input, 'fetch_operational_pair', return_value=(
                 np.full((512, 1024, 3), 90, dtype=np.uint8),
                 {'lasco_time': observed.strftime('%Y-%m-%d %H:%M:%S')})):
            worker = main_cme_gui.DateRangeDownloadWorker(self.when, self.when)
            results = []
            worker.downloaded.connect(results.append)
            worker.run()
            self.assertEqual(len(results[0]), 1)
            self.assertIn('11:05:00', results[0][0]['title'])

    def test_quiet_downloaded_frame_is_not_found_instead_of_failed(self):
        mask = np.zeros((512, 1024), dtype=np.uint8)
        pipe = MagicMock()
        pipe.process_image.return_value = {'params': {'gcs_height': 3.0, 'gcs_mean_iou': 0.05},
                                           'mask': mask}
        event = {'id': 'FETCH-01', 'title': 'quiet', 'path': str(self.path),
                 'expected_mode': 'Any', 'expect_cme': False, 'desc': ''}
        with patch.object(main_cme_gui, 'CMEAutomationPipeline', return_value=pipe):
            worker = main_cme_gui.AutoTestWorker([event], delay_sec=0)
            finished, summary = [], []
            worker.sig_test_finished.connect(lambda i, e, ok, t: finished.append((e, ok)))
            worker.sig_all_finished.connect(lambda *a: summary.append(a))
            worker.run()
            gui = main_cme_gui.TestsGui([event])
        self.addCleanup(gui.close)
        evt, ok = finished[0]
        self.assertTrue(ok)
        self.assertEqual(evt['verdict'], 'nan')
        self.assertEqual(summary[0][2], 0)
        gui.on_test_finished(0, evt, ok, 1.0)
        self.assertTrue(gui.table_audit.item(0, 2).text().startswith('nan'))
        gui.on_all_finished(True, 1, 0, 1.0)
        self.assertIn('1 nan', gui.lbl_verdict_badge.text())
        out = self.root / 'output_results'
        with patch.object(download_output, 'OUTPUT_ROOT', out),              patch.object(main_cme_gui.QtWidgets.QMessageBox, 'information'):
            gui.btn_save_csv.click()
        saved = list(out.rglob('cme_results_*.csv'))
        self.assertEqual(len(saved), 1)
        self.assertEqual(str(saved[0]), gui.lbl_saved_csv.toolTip())
        import csv
        rows = list(csv.DictReader(saved[0].open(encoding='utf-8-sig')))
        self.assertEqual(rows[0]['verdict'], 'nan')
        self.assertEqual(rows[0]['gcs_lon_deg'], 'nan')
        self.assertEqual(rows[0]['image_time_utc'], '2025-11-11 11:00:00')

    def test_download_folders_follow_the_image_date(self):
        out = self.root / 'out'
        start = datetime(2024, 5, 10, 23, 30)
        def fetch(when):
            return np.full((512, 1024, 3), 90, dtype=np.uint8), {'lasco_time': when.strftime('%Y-%m-%d %H:%M:%S')}
        runs = []
        with patch.object(download_output, 'OUTPUT_ROOT', out), \
             patch.object(temporal_input, 'fetch_operational_pair', side_effect=fetch):
            for _ in range(2):
                worker = main_cme_gui.DateRangeDownloadWorker(start, start + timedelta(hours=1),
                                                              interval_seconds=1800)
                results = []
                worker.downloaded.connect(results.append)
                worker.run()
                runs.append((worker, results[0]))
        worker, events = runs[0]
        days = {Path(e['path']).parent.parent.name for e in events}
        self.assertEqual(days, {'2024-05-10', '2024-05-11'})
        for e in events:
            self.assertEqual(Path(e['path']).parent.parent.name, e['title'][:10])
            self.assertTrue((Path(e['path']).parent / 'request.json').is_file())
        self.assertEqual(Path(worker.output_folder).parent.name, '2024-05-10')
        self.assertEqual(len({Path(p).name for p in worker.output_folders.values()}), 1)
        self.assertNotEqual(set(runs[0][0].output_folders.values()), set(runs[1][0].output_folders.values()))

    def test_worker_does_not_load_models_in_the_gui_thread(self):
        with patch.object(main_cme_gui, 'CMEAutomationPipeline') as loader:
            worker = main_cme_gui.AutoTestWorker([])
            loader.assert_not_called()
            worker.run()
            loader.assert_called_once()


if __name__ == '__main__':
    unittest.main()
