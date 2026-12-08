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

    def test_disable_rescue_seed_voxels_mean_prob_and_closing(self) -> None:
        probs = np.zeros((28, 28, 28), dtype=np.float32)
        # 1) High-conf 2-voxel micro-speck (peak 0.96, vol=2mm^3): bypassed at rescue=0.85, removed at rescue=1.01
        probs[3:5, 3, 3] = 0.96
        # 2) Diffuse low-mean haze with single noisy spike voxel of 0.90 (4x4x4=64 vox)
        probs[2:6, 16:20, 16:20] = 0.25
        probs[3, 17, 17] = 0.90
        # 3) Thick lesion split by a 1-voxel gap along x (x=10..12 and x=14..16, y=10..14, z=10..14)
        probs[10:13, 10:15, 10:15] = 0.88
        probs[14:17, 10:15, 10:15] = 0.88

        # rescue=1.01 drops micro-speck; min_seed_voxels=3 drops single-spike haze; close_iters=1 bridges split
        cfg = HysteresisConfig(
            tau_seed=0.85,
            tau_grow=0.20,
            min_z_span=2,
            min_volume_mm3=15.0,
            high_conf_rescue=1.01,
            min_seed_voxels=3,
            min_mean_prob=0.50,
            close_iters=1,
        )
        mask = hysteresis_postprocess(probs, spacing=(1.0, 1.0, 1.0), config=cfg, z_axis=2)
        self.assertEqual(int(mask[3:5, 3, 3].sum()), 0)
        self.assertEqual(int(mask[2:6, 16:20, 16:20].sum()), 0)
        from scipy.ndimage import label as cc_label
        _, n_cc = cc_label(mask)
        self.assertEqual(n_cc, 1)  # two halves merged across 1-voxel gap into ONE 6-connected component!

    def test_calibrate_memoized_exact_equivalence(self) -> None:
        from scipy.ndimage import label as cc_label
        from trials_g02.postprocess.calibrate import (
            _evaluate_crop_all_configs_exact,
            _exact_detect_lesions_fallback,
            _score_case_mask_fast,
        )

        rng = np.random.default_rng(7)
        probs = rng.uniform(0.0, 0.30, size=(24, 24, 24)).astype(np.float32)
        gt = np.zeros((24, 24, 24), dtype=bool)
        # Lesion A (split by 1-voxel crack)
        probs[4:7, 4:8, 4:8] = 0.86
        probs[8:11, 4:8, 4:8] = 0.82
        gt[4:11, 4:8, 4:8] = True
        # Lesion B (small high-conf)
        probs[16:18, 16:18, 16:18] = 0.93
        gt[16:18, 16:18, 16:18] = True
        # Single-spike FP haze
        probs[14:18, 3:7, 14:18] = 0.38
        probs[15, 4, 15] = 0.91

        spacing = (0.8, 0.8, 1.2)
        grid = []
        for ts in (0.60, 0.85, 0.92):
            for tg in (0.20, 0.35, 0.50):
                for mv in (0.0, 20.0):
                    for mz in (1, 3):
                        for hr in (0.85, 1.01):
                            for ms in (1, 3):
                                for ci in (0, 1):
                                    grid.append(
                                        HysteresisConfig(
                                            tau_seed=ts, tau_grow=tg, min_volume_mm3=mv,
                                            min_z_span=mz, high_conf_rescue=hr,
                                            min_seed_voxels=ms, close_iters=ci,
                                        ).__dict__
                                    )
        fast_stats = _evaluate_crop_all_configs_exact(
            probs, gt, spacing, grid, _exact_detect_lesions_fallback, z_axis=2
        )
        gt_lab, n_ref = cc_label(gt)
        gt_lab = gt_lab.astype(np.int16)
        gt_vox = int(np.count_nonzero(gt))
        # Check exact match on a deterministic spread of 32 configs (including edge cases)
        for i in range(0, len(grid), max(1, len(grid) // 32)):
            cfg = HysteresisConfig(**grid[i])
            pred = hysteresis_postprocess(probs, spacing=spacing, config=cfg, z_axis=2)
            ref = _score_case_mask_fast(pred, gt_lab, int(n_ref), gt_vox, _exact_detect_lesions_fallback)
            self.assertEqual(fast_stats[i], ref, f"Mismatch at grid[{i}]={grid[i]}")

    def test_v3_multislice_rescue_and_relative_floor_equivalence(self) -> None:
        from scipy.ndimage import label as cc_label
        from trials_g02.postprocess.calibrate import (
            _evaluate_crop_all_configs_exact,
            _exact_detect_lesions_fallback,
            _score_case_mask_fast,
        )

        # Case 1: Normal scan (no giant tumor) with single-slice high-conf spike vs genuine multi-slice micro-lesion
        probs = np.zeros((20, 20, 20), dtype=np.float32)
        gt = np.zeros((20, 20, 20), dtype=bool)
        probs[2:4, 2:4, 2] = 0.96  # single-slice z_span=1, vol=4 mm^3 -> must NOT be rescued!
        probs[10:13, 10:13, 10:13] = 0.94  # 3x3x3=27 mm^3, z_span=3 -> MUST be rescued!
        gt[10:13, 10:13, 10:13] = True
        cfg = HysteresisConfig(
            tau_seed=0.70, tau_grow=0.25, min_volume_mm3=250.0, min_z_span=3,
            high_conf_rescue=0.90, rescue_min_vol_mm3=20.0, rescue_min_z_span=2,
            min_rel_vol_ratio=0.002,
        )
        m = hysteresis_postprocess(probs, spacing=(1.0, 1.0, 1.0), config=cfg, z_axis=2)
        self.assertEqual(int(m[2:4, 2:4, 2].sum()), 0)
        self.assertEqual(int(m[10:13, 10:13, 10:13].sum()), 27)

        # Case 2: Giant-tumor scan (via voxel spacing 10x10x10 = 1000 mm^3/vox -> 6x6x6 = 216,000 mm^3)
        # Satellite of 1 vox = 1000 mm^3 is < 0.01 * 216,000 = 2160 mm^3 -> dropped by min_rel_vol_ratio=0.01!
        probs2 = np.zeros((16, 16, 16), dtype=np.float32)
        gt2 = np.zeros((16, 16, 16), dtype=bool)
        probs2[1:7, 1:7, 1:7] = 0.98
        gt2[1:7, 1:7, 1:7] = True
        probs2[12, 12, 12] = 0.97
        spacing2 = (10.0, 10.0, 10.0)
        grid = [
            HysteresisConfig(
                tau_seed=0.7, tau_grow=0.25, min_volume_mm3=250.0, min_z_span=1,
                high_conf_rescue=hr, rescue_min_vol_mm3=20.0, rescue_min_z_span=2,
                min_rel_vol_ratio=rel,
            ).__dict__
            for hr in (0.90, 1.01) for rel in (0.0, 0.01)
        ]
        fast = _evaluate_crop_all_configs_exact(probs2, gt2, spacing2, grid, _exact_detect_lesions_fallback, z_axis=2)
        gt_lab, n_ref = cc_label(gt2)
        for i, cd in enumerate(grid):
            p = hysteresis_postprocess(probs2, spacing=spacing2, config=HysteresisConfig(**cd), z_axis=2)
            ref = _score_case_mask_fast(p, gt_lab.astype(np.int16), int(n_ref), int(gt2.sum()), _exact_detect_lesions_fallback)
            self.assertEqual(fast[i], ref)
        # With rel=0.01, satellite dropped -> fp50 == 0!
        self.assertEqual(fast[1]["fp50"], 0)
        self.assertEqual(fast[0]["fp50"], 1)


if __name__ == "__main__":
    unittest.main()
