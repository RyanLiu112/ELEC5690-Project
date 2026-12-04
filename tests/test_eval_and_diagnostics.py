"""Unit tests for preflight verification, ranking, diagnostics, bootstrap, and viz."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import nibabel as nib
import numpy as np

from trials_g02.eval.diagnostics import evaluate_case_size_stratified, paired_bootstrap_ci
from trials_g02.eval.official_eval import compute_course_ranks, verify_prediction_set
from trials_g02.viz.visualize import plot_ablation_bars, plot_case_overlay


class TestEvalDiagnosticsAndViz(unittest.TestCase):
    def test_preflight_catches_class2_bug_and_missing_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            gt_dir, pr_dir = t / "gt", t / "pr"
            gt_dir.mkdir()
            pr_dir.mkdir()
            aff = np.eye(4)
            gt = np.zeros((16, 16, 16), dtype=np.uint8)
            gt[4:8, 4:8, 4:8] = 1
            nib.save(nib.Nifti1Image(gt, aff), str(gt_dir / "c1.nii.gz"))

            # Non-binary label=2 bug must raise ValueError
            bad_pr = (gt * 2).astype(np.uint8)
            nib.save(nib.Nifti1Image(bad_pr, aff), str(pr_dir / "c1.nii.gz"))
            with self.assertRaises(ValueError):
                verify_prediction_set(["c1"], pr_dir, gt_dir)

            # Valid binary prediction passes cleanly
            nib.save(nib.Nifti1Image(gt, aff), str(pr_dir / "c1.nii.gz"))
            verify_prediction_set(["c1"], pr_dir, gt_dir)

            # Missing second case fails loudly
            with self.assertRaises(ValueError):
                verify_prediction_set(["c1", "c2"], pr_dir, gt_dir)

    def test_size_stratified_diagnostics_and_bootstrap(self) -> None:
        gt = np.zeros((32, 32, 32), dtype=np.uint8)
        gt[2:5, 2:5, 2:5] = 1  # 27 mm^3 (<100)
        gt[14:24, 14:24, 14:24] = 1  # 1000 mm^3 (1k-10k)

        # Prediction catches large lesion perfectly, misses small lesion, adds 1 FP
        pr = np.zeros_like(gt)
        pr[14:24, 14:24, 14:24] = 1
        pr[28:30, 28:30, 28:30] = 1

        res = evaluate_case_size_stratified(pr, gt, spacing=(1.0, 1.0, 1.0))
        self.assertEqual(res["n_gt"], 2)
        self.assertEqual(res["tp_gt05"], 1)
        self.assertEqual(res["fp_gt05"], 1)
        self.assertEqual(res["fn_gt05"], 1)

        boot = paired_bootstrap_ci([0.50, 0.60, 0.55, 0.70, 0.65], [0.65, 0.72, 0.68, 0.78, 0.75], n_boot=500)
        self.assertGreater(boot["mean_diff"], 0.08)
        self.assertGreater(boot["ci95_low"], 0.0)

    def test_course_ranking_and_plots(self) -> None:
        ranks = compute_course_ranks(
            {
                "B0": {
                    "lesion_dice_per_case": 0.60,
                    "lesion_dice": 0.72,
                    "lesion_precision": 0.45,
                    "lesion_precision_greater_zero": 0.70,
                    "lesion_recall": 0.35,
                    "lesion_recall_greater_zero": 0.55,
                },
                "M4": {
                    "lesion_dice_per_case": 0.68,
                    "lesion_dice": 0.76,
                    "lesion_precision": 0.54,
                    "lesion_precision_greater_zero": 0.82,
                    "lesion_recall": 0.44,
                    "lesion_recall_greater_zero": 0.66,
                },
            }
        )
        self.assertEqual(ranks["M4"]["mean_rank"], 1.0)
        self.assertEqual(ranks["B0"]["mean_rank"], 2.0)

        with tempfile.TemporaryDirectory() as tmp:
            out_bar = plot_ablation_bars(
                {"B0": ranks["B0"], "M4": ranks["M4"]},
                ["lesion_dice_per_case", "lesion_precision", "lesion_recall"],
                Path(tmp) / "bars.png",
            )
            self.assertTrue(out_bar.exists() and out_bar.stat().st_size > 1000)

            ct = np.random.default_rng(0).uniform(-100, 200, size=(32, 32, 12)).astype(np.float32)
            gt = np.zeros((32, 32, 12), dtype=np.uint8)
            gt[10:18, 10:18, 4:8] = 1
            ct_p, gt_p = Path(tmp) / "ct.nii.gz", Path(tmp) / "gt.nii.gz"
            nib.save(nib.Nifti1Image(ct, np.eye(4)), str(ct_p))
            nib.save(nib.Nifti1Image(gt, np.eye(4)), str(gt_p))
            out_ov = plot_case_overlay(ct_p, gt_p, Path(tmp) / "overlay.png", gt_p, gt_p, title="Test")
            self.assertTrue(out_ov.exists() and out_ov.stat().st_size > 1000)


if __name__ == "__main__":
    unittest.main()
