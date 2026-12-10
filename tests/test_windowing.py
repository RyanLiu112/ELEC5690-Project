"""Unit tests for physics-based multi-window CT transform (100% from-scratch, zero external models)."""

from __future__ import annotations

import unittest
import numpy as np

from trials_g02.data.windowing import DEFAULT_WINDOWS, apply_multi_window


class TestWindowing(unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main()
