import os
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from gcs.fit_mask import fit_mask, read_mask_jpg


class FitMaskTests(unittest.TestCase):
    def test_rejects_anything_except_jpeg(self):
        with self.assertRaises(ValueError):
            read_mask_jpg("mask.png")

    def test_empty_jpeg_mask_is_nan(self):
        folder = tempfile.mkdtemp()
        path = os.path.join(folder, "mask.jpg")
        self.addCleanup(lambda: Path(path).unlink(missing_ok=True))
        blank = np.zeros((512, 1024), np.uint8)
        cv2.imwrite(path, blank)
        row = fit_mask(path)
        self.assertEqual(row["cme_type"], "nan")
        self.assertIsNone(row["lon"])
        self.assertIsNone(row["height"])

    def test_class_values_survive_jpeg(self):
        folder = tempfile.mkdtemp()
        path = os.path.join(folder, "mask.jpg")
        labels = np.zeros((512, 1024), np.uint8)
        labels[200:260, 100:160] = 2
        labels[200:260, 700:760] = 1
        cv2.imwrite(path, labels, [cv2.IMWRITE_JPEG_QUALITY, 100])
        back = read_mask_jpg(path)
        self.assertGreater(int((back == 2).sum()), 0)
        self.assertGreater(int((back == 1).sum()), 0)


if __name__ == "__main__":
    unittest.main()
