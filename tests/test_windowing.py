"""Unit tests for multi-window CT transform and Track B liver ROI/SDM utilities."""

from __future__ import annotations

import unittest
import numpy as np

from trials_g02.data.liver_roi import (
    compute_liver_bbox,
    compute_liver_sdm,
    crop_to_bbox,
    gate_predictions_by_liver,
    uncrop_from_bbox,
)
from trials_g02.data.windowing import DEFAULT_WINDOWS, apply_multi_window


class TestWindowingAndLiverROI(unittest.TestCase):
    def test_multi_window_handles_vendor_outliers(self) -> None:
        # Include GE padding (-3024), Siemens padding (-2048), liver (100), hypodense lesion (55), metal (+13117)
        vol = np.zeros((16, 16, 16), dtype=np.float32)
        vol[0, 0, 0] = -3024.0
        vol[0, 0, 1] = -2048.0
        vol[4:8, 4:8, 4:8] = 100.0
        vol[5:7, 5:7, 5:7] = 55.0
        vol[-1, -1, -1] = 13117.0

        mw = apply_multi_window(vol, DEFAULT_WINDOWS)
        self.assertEqual(mw.shape, (3, 16, 16, 16))
        self.assertEqual(mw.dtype, np.float32)
        self.assertGreaterEqual(float(mw.min()), 0.0)
        self.assertLessEqual(float(mw.max()), 1.0)

        # Narrow liver window (ch0) must give sharper lesion-vs-parenchyma contrast than wide window (ch2)
        c0_diff = abs(float(mw[0, 4, 4, 4] - mw[0, 5, 5, 5]))
        c2_diff = abs(float(mw[2, 4, 4, 4] - mw[2, 5, 5, 5]))
        self.assertGreater(c0_diff, 3.0 * c2_diff)

    def test_liver_sdm_and_reversible_bbox_crop(self) -> None:
        liver = np.zeros((40, 40, 40), dtype=np.uint8)
        liver[10:25, 12:28, 15:30] = 1
        spacing = (1.0, 1.0, 1.0)

        sdm = compute_liver_sdm(liver, spacing, clip_mm=20.0)
        self.assertEqual(sdm.shape, liver.shape)
        self.assertGreaterEqual(float(sdm.min()), 0.0)
        self.assertLessEqual(float(sdm.max()), 1.0)
        # Center of liver must be > 0.5; far corner outside liver must be < 0.5
        self.assertGreater(float(sdm[17, 20, 22]), 0.55)
        self.assertLess(float(sdm[0, 0, 0]), 0.45)

        bbox = compute_liver_bbox(liver, spacing, margin_mm=5.0)
        cropped = crop_to_bbox(liver, bbox)
        restored = uncrop_from_bbox(cropped, liver.shape, bbox)
        np.testing.assert_array_equal(restored, liver)

        # Extra-hepatic FP at (0, 0, 0) must be suppressed while intra-hepatic lesion at (17, 20, 22) survives
        pred = np.zeros_like(liver)
        pred[0:2, 0:2, 0:2] = 1
        pred[16:19, 19:22, 21:24] = 1
        gated = gate_predictions_by_liver(pred, liver, spacing=spacing, dilate_mm=4.0)
        self.assertEqual(int(gated[0:2, 0:2, 0:2].sum()), 0)
        self.assertEqual(int(gated[16:19, 19:22, 21:24].sum()), 27)


if __name__ == "__main__":
    unittest.main()
