"""Unit tests for leak-free 3D component FP reranker (`scripts/eval_cc_reranker.py`)."""

from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

import nibabel as nib
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("eval_cc_reranker", REPO_ROOT / "scripts" / "eval_cc_reranker.py")
assert SPEC is not None and SPEC.loader is not None
MOD = importlib.util.module_from_spec(SPEC)
sys.modules["eval_cc_reranker"] = MOD
SPEC.loader.exec_module(MOD)


class TestCCReranker(unittest.TestCase):
    def test_fit_l2_logreg_separable(self) -> None:
        rng = np.random.default_rng(42)
        X_pos = rng.normal(loc=2.0, scale=0.4, size=(40, 3))
        X_neg = rng.normal(loc=-2.0, scale=0.4, size=(40, 3))
        X = np.vstack([X_pos, X_neg])
        y = np.array([1.0] * 40 + [0.0] * 40)
        w_sw = np.ones_like(y)
        w, b = MOD.fit_l2_logreg(X, y, w_sw, C=1.0)
        preds = MOD.predict_l2_logreg(X, w, b)
        acc = np.mean((preds >= 0.5) == (y >= 0.5))
        self.assertGreater(acc, 0.98)

    def test_extract_and_nested_cv_all_feature_groups(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            gt_dir = root / "gt"
            prob_dir = root / "prob"
            m1_dir = root / "m1"
            m2_dir = root / "m2"
            ct_dir = root / "ct"
            liv_dir = root / "liver"
            for d in (gt_dir, prob_dir, m1_dir, m2_dir, ct_dir, liv_dir):
                d.mkdir()

            aff = np.diag([1.0, 1.0, 2.0, 1.0])
            shape = (24, 24, 16)
            records = {}
            comps = {}
            gbboxes = {}
            outer_folds = []

            # 8 synthetic cases (2 empty scans + 6 lesion scans with extra-hepatic tubular FP)
            for i in range(8):
                cid = f"SYN-{i:02d}"
                gt = np.zeros(shape, dtype=np.uint8)
                liver = np.zeros(shape, dtype=np.uint8)
                liver[2:14, 2:14, 2:12] = 1
                ct = np.full(shape, 100.0, dtype=np.float32)  # venous liver parenchyma
                p1 = np.zeros(shape, dtype=np.float32)
                p2 = np.zeros(shape, dtype=np.float32)

                if i >= 2:
                    # True spherical hypodense lesion inside liver agreed by both models
                    gt[5:10, 5:10, 4:9] = 1
                    ct[5:10, 5:10, 4:9] = 35.0
                    p1[5:10, 5:10, 4:9] = 0.95
                    p2[5:10, 5:10, 4:9] = 0.92

                # Extra-hepatic high-HU elongated single-model FP (present in all 8 scans incl. empty!)
                p1[18:20, 14:22, 10:12] = 0.96
                p2[18:20, 14:22, 10:12] = 0.15
                ct[18:20, 14:22, 10:12] = 240.0

                pf = 0.5 * (p1 + p2)  # peak on FP = 0.555 >= min_seed=0.45
                nib.save(nib.Nifti1Image(gt, aff), str(gt_dir / f"{cid}.nii.gz"))
                nib.save(nib.Nifti1Image(liver, aff), str(liv_dir / f"{cid}.nii.gz"))
                nib.save(nib.Nifti1Image(ct, aff), str(ct_dir / f"{cid}_0000.nii.gz"))
                for d, arr in ((prob_dir, pf), (m1_dir, p1), (m2_dir, p2)):
                    np.savez_compressed(
                        str(d / f"{cid}.npz"),
                        probabilities=np.transpose(arr, (2, 1, 0)).astype(np.float16),
                    )

                rec, comp_c, gbb = MOD.extract_case_candidates(
                    case_id=cid,
                    prob_path=prob_dir / f"{cid}.npz",
                    gt_path=gt_dir / f"{cid}.nii.gz",
                    tau_grow=0.25,
                    min_seed=0.45,
                    member_prob_dirs=[m1_dir, m2_dir],
                    ct_dir=ct_dir,
                    liver_dir=liv_dir,
                )
                records[cid] = rec
                comps[cid] = comp_c
                gbboxes[cid] = gbb
                self.assertEqual(len(rec.candidates), 1 if i < 2 else 2)

            outer_folds = [
                ["SYN-00", "SYN-02", "SYN-04", "SYN-06"],
                ["SYN-01", "SYN-03", "SYN-05", "SYN-07"],
            ]
            fnames = (
                MOD.PROB_MORPH_FEATURES
                + MOD.CONSENSUS_FEATURES
                + MOD.HU_FEATURES
                + MOD.LIVER_FEATURES
            )
            kept, meta = MOD.run_nested_reranker(
                records, outer_folds, feat_names=fnames, use_empty_gate=True
            )
            self.assertEqual(len(meta["feature_importance"]), len(fnames))
            # Both empty scans should be suppressed and lesions preserved!
            self.assertEqual(kept["SYN-00"], [])
            self.assertEqual(kept["SYN-01"], [])
            for i in range(2, 8):
                self.assertEqual(len(kept[f"SYN-{i:02d}"]), 1)

            pred_dir = root / "preds"
            MOD.write_oof_masks(list(records.keys()), kept, comps, gbboxes, gt_dir, pred_dir)
            for i in range(8):
                arr = np.asarray(nib.load(str(pred_dir / f"SYN-{i:02d}.nii.gz")).dataobj)
                self.assertEqual(arr.dtype, np.uint8)
                self.assertTrue(set(np.unique(arr).tolist()).issubset({0, 1}))
                if i < 2:
                    self.assertEqual(int(arr.sum()), 0)
                else:
                    self.assertGreater(int(arr.sum()), 100)


if __name__ == "__main__":
    unittest.main()
