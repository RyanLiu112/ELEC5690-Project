"""Unit tests for 3D Hysteresis (Seed-and-Grow) & physical-prior post-processing."""

from __future__ import annotations

import unittest
import numpy as np

from trials_g02.postprocess.hysteresis import HysteresisConfig, hysteresis_postprocess


class TestHysteresisPostprocess(unittest.TestCase):
    def test_seed_grow_decoupling_and_speckle_rejection(self) -> None:
        probs = np.zeros((32, 32, 32), dtype=np.float32)

        # 1) Genuine lesion: outer shell 0.45 (5x5x5 = 125 mm^3, z_span=5), core 0.80 (3x3x3)
        probs[10:15, 10:15, 10:15] = 0.45
        probs[11:14, 11:14, 11:14] = 0.80

        # 2) Low-confidence false positive blob (peak 0.55 < tau_seed=0.65) -> must be rejected!
        probs[2:6, 2:6, 2:6] = 0.55

        # 3) Single-slice artifact (z_span=1, peak 0.72 < high_conf_rescue=0.85) -> must be rejected!
        probs[24:28, 24:28, 20] = 0.72

        # 4) Very high-confidence micro-lesion (2x2x2 = 8 mm^3 < 12 mm^3, peak 0.92 >= rescue) -> kept!
        probs[22:24, 4:6, 22:24] = 0.92

        cfg = HysteresisConfig(
            tau_seed=0.65,
            tau_grow=0.40,
            min_z_span=2,
            min_volume_mm3=12.0,
            high_conf_rescue=0.85,
        )
        mask = hysteresis_postprocess(probs, spacing=(1.0, 1.0, 1.0), config=cfg, z_axis=2)

        self.assertEqual(mask.dtype, np.uint8)
        self.assertTrue(set(np.unique(mask).tolist()).issubset({0, 1}))
        # Full 5x5x5 boundary of genuine lesion must be preserved (125 voxels!)
        self.assertEqual(int(mask[10:15, 10:15, 10:15].sum()), 125)
        # Low-conf FP rejected
        self.assertEqual(int(mask[2:6, 2:6, 2:6].sum()), 0)
        # Single-slice artifact rejected
        self.assertEqual(int(mask[24:28, 24:28, 20].sum()), 0)
        # High-conf micro-lesion rescued
        self.assertEqual(int(mask[22:24, 4:6, 22:24].sum()), 8)

    def test_empty_volume_returns_zero_mask(self) -> None:
        probs = np.full((16, 16, 16), 0.25, dtype=np.float32)
        mask = hysteresis_postprocess(probs, spacing=(1.0, 1.0, 1.0))
        self.assertEqual(int(mask.sum()), 0)


if __name__ == "__main__":
    unittest.main()
