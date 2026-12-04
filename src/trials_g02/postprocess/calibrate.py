"""Leak-free Nested Cross-Validation calibration for 3D Hysteresis post-processing.

Given out-of-fold (OOF) foreground probability maps saved as `<case_id>.npz`
(or `.nii.gz`) across all 5 folds:
1. For each held-out fold f in 0..4, searches the candidate (tau_seed, tau_grow,
   min_volume_mm3) grid ONLY on the OTHER 4 folds using the exact official
   `evaluate.py` 6-metric mean rank.
2. Applies the selected configuration strictly to fold f (zero leakage!).
3. Also fits a single global deployment configuration across all 80 OOF cases
   for Docker packaging (`best_postprocess.json`).
"""

from __future__ import annotations

import argparse
import itertools
import json
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import nibabel as nib
import numpy as np

from trials_g02.eval.official_eval import RANKED_METRICS, run_official_eval
from trials_g02.postprocess.hysteresis import HysteresisConfig, hysteresis_postprocess


def load_prob_volume(prob_path: Path) -> np.ndarray:
    """Load a 3D foreground probability volume from nnU-Net `.npz` or `.nii.gz`."""
    if prob_path.suffix == ".npz":
        arr = np.load(str(prob_path))["probabilities"]
        # nnU-Net saves (C, Z, Y, X); extract foreground class 1 and transpose to (X, Y, Z)
        fg = arr[1] if arr.ndim == 4 else arr
        return np.transpose(fg, (2, 1, 0)).astype(np.float32, copy=False)
    im = nib.load(str(prob_path))
    return np.asarray(im.dataobj, dtype=np.float32)


def _rank_candidates(results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Compute exact course-style mean rank across the 6 official metrics (lower rank = better)."""
    n = len(results)
    if n == 0:
        return []
    ranks = np.zeros((n, len(RANKED_METRICS)), dtype=np.float64)
    for m_idx, metric in enumerate(RANKED_METRICS):
        vals = np.array([r["metrics"][metric] for r in results], dtype=np.float64)
        # Higher is better for all 6 course metrics
        order = np.argsort(-vals)
        for rank_pos, idx in enumerate(order, start=1):
            ranks[idx, m_idx] = float(rank_pos)

    out = []
    for i, r in enumerate(results):
        item = dict(r)
        item["mean_rank"] = round(float(ranks[i].mean()), 4)
        item["mean_6metric"] = round(float(np.mean([r["metrics"][m] for m in RANKED_METRICS])), 4)
        out.append(item)
    out.sort(key=lambda x: (x["mean_rank"], -x["mean_6metric"]))
    return out


def evaluate_config_on_cases(
    case_ids: Sequence[str],
    prob_dir: Path,
    gt_dir: Path,
    config: HysteresisConfig,
    liver_dir: Path | None = None,
) -> Dict[str, float]:
    """Post-process probabilities for `case_ids` and score with official evaluate.py."""
    with tempfile.TemporaryDirectory(prefix="trials_cal_") as tmp:
        tmp_path = Path(tmp)
        pred_dir = tmp_path / "preds"
        metrics_dir = tmp_path / "metrics"
        pred_dir.mkdir()

        for cid in case_ids:
            gt_path = gt_dir / f"{cid}.nii.gz"
            gt_img = nib.load(str(gt_path))
            spacing = tuple(float(z) for z in gt_img.header.get_zooms()[:3])

            prob_path = prob_dir / f"{cid}.npz"
            if not prob_path.exists():
                prob_path = prob_dir / f"{cid}.nii.gz"
            probs = load_prob_volume(prob_path)

            liver_mask = None
            if liver_dir is not None and (liver_dir / f"{cid}.nii.gz").exists():
                liver_mask = np.asarray(nib.load(str(liver_dir / f"{cid}.nii.gz")).dataobj)

            mask = hysteresis_postprocess(
                probs, spacing=spacing, config=config, z_axis=2, liver_mask=liver_mask
            )
            nib.save(nib.Nifti1Image(mask, gt_img.affine, gt_img.header.copy()), str(pred_dir / f"{cid}.nii.gz"))

        metrics = run_official_eval(
            case_ids=list(case_ids),
            pred_dir=pred_dir,
            gt_dir=gt_dir,
            metrics_dir=metrics_dir,
        )
        return metrics


def build_grid(
    tau_seeds: Sequence[float] = (0.50, 0.60, 0.70, 0.75),
    tau_grows: Sequence[float] = (0.30, 0.40, 0.50),
    min_vols: Sequence[float] = (0.0, 15.0, 30.0),
    min_z_spans: Sequence[int] = (1, 2),
) -> List[HysteresisConfig]:
    grid: List[HysteresisConfig] = []
    for ts, tg, mv, mz in itertools.product(tau_seeds, tau_grows, min_vols, min_z_spans):
        if tg > ts:
            continue
        grid.append(HysteresisConfig(tau_seed=ts, tau_grow=tg, min_volume_mm3=mv, min_z_span=mz))
    return grid


def nested_cv_calibrate(
    splits_path: Path,
    prob_dir: Path,
    gt_dir: Path,
    out_dir: Path,
    liver_dir: Path | None = None,
) -> Dict[str, Any]:
    """Run leak-free Nested 5-Fold CV calibration and save final calibrated OOF predictions."""
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(splits_path, "r", encoding="utf-8") as f:
        splits = json.load(f)

    grid = build_grid()
    all_oof_pred_dir = out_dir / "nested_oof_predictions"
    all_oof_pred_dir.mkdir(exist_ok=True)
    fold_records = []

    for fold_idx, sp in enumerate(splits):
        cal_ids = sp["train"]
        test_ids = sp["val"]

        cand_results = []
        for cfg in grid:
            m = evaluate_config_on_cases(cal_ids, prob_dir, gt_dir, cfg, liver_dir=liver_dir)
            cand_results.append({"config": cfg.__dict__, "metrics": m})

        ranked = _rank_candidates(cand_results)
        best_cfg = HysteresisConfig(**ranked[0]["config"])

        # Apply frozen best_cfg strictly to held-out fold `test_ids`
        for cid in test_ids:
            gt_img = nib.load(str(gt_dir / f"{cid}.nii.gz"))
            spacing = tuple(float(z) for z in gt_img.header.get_zooms()[:3])
            prob_path = prob_dir / f"{cid}.npz"
            if not prob_path.exists():
                prob_path = prob_dir / f"{cid}.nii.gz"
            probs = load_prob_volume(prob_path)
            liver_mask = None
            if liver_dir is not None and (liver_dir / f"{cid}.nii.gz").exists():
                liver_mask = np.asarray(nib.load(str(liver_dir / f"{cid}.nii.gz")).dataobj)
            mask = hysteresis_postprocess(probs, spacing=spacing, config=best_cfg, z_axis=2, liver_mask=liver_mask)
            nib.save(
                nib.Nifti1Image(mask, gt_img.affine, gt_img.header.copy()),
                str(all_oof_pred_dir / f"{cid}.nii.gz"),
            )

        fold_records.append(
            {
                "fold": fold_idx,
                "selected_config": best_cfg.__dict__,
                "cal_metrics": ranked[0]["metrics"],
            }
        )

    all_ids = [cid for sp in splits for cid in sp["val"]]
    nested_metrics = run_official_eval(
        case_ids=all_ids,
        pred_dir=all_oof_pred_dir,
        gt_dir=gt_dir,
        metrics_dir=out_dir / "nested_oof_official_metrics",
    )

    # Fit deployment config on all 80 OOF cases for Docker submission
    full_results = []
    for cfg in grid:
        m = evaluate_config_on_cases(all_ids, prob_dir, gt_dir, cfg, liver_dir=liver_dir)
        full_results.append({"config": cfg.__dict__, "metrics": m})
    full_ranked = _rank_candidates(full_results)

    summary = {
        "nested_cv_oof_metrics": nested_metrics,
        "per_fold_selection": fold_records,
        "deployment_config": full_ranked[0]["config"],
        "deployment_oof_metrics": full_ranked[0]["metrics"],
    }
    with open(out_dir / "calibration_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    with open(out_dir / "best_postprocess.json", "w", encoding="utf-8") as f:
        json.dump(full_ranked[0]["config"], f, indent=2)

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Leak-free nested-CV calibration for 3D hysteresis post-processing.")
    parser.add_argument("--splits", type=Path, required=True)
    parser.add_argument("--prob-dir", type=Path, required=True)
    parser.add_argument("--gt-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--liver-dir", type=Path, default=None)
    args = parser.parse_args()

    summary = nested_cv_calibrate(args.splits, args.prob_dir, args.gt_dir, args.out_dir, args.liver_dir)
    print(json.dumps(summary["nested_cv_oof_metrics"], indent=2))


if __name__ == "__main__":
    main()
