"""Diagnostic & statistical analysis suite for CVPR-style reporting and error analysis.

Complements (never replaces) official `evaluate.py` scores with:
1. Lesion-volume stratified recall (<100, 100-1k, 1k-10k, >=10k mm^3) using 3D 6-conn
   one-to-one greedy IoU matching (at IoU > 0.5 and IoU > 0).
2. Per-center breakdown (Egypt vs China) to inspect cross-center stability.
3. Paired patient-level bootstrap 95% confidence intervals & Wilcoxon signed-rank test
   comparing Baseline vs Proposed methods on identical patient sets.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import nibabel as nib
import numpy as np
from scipy.ndimage import find_objects, label as cc_label
from scipy.stats import wilcoxon

from trials_g02.data.audit import infer_center


SIZE_BINS: Tuple[Tuple[str, float, float], ...] = (
    ("<100", 0.0, 100.0),
    ("100-1k", 100.0, 1000.0),
    ("1k-10k", 1000.0, 10000.0),
    (">=10k", 10000.0, float("inf")),
)


def _bin_name(vol_mm3: float) -> str:
    for name, lo, hi in SIZE_BINS:
        if lo <= vol_mm3 < hi:
            return name
    return ">=10k"


def evaluate_case_size_stratified(
    pred_bin: np.ndarray,
    gt_bin: np.ndarray,
    spacing: Tuple[float, float, float],
) -> Dict[str, Any]:
    """Compute per-case Dice and per-lesion greedy one-to-one IoU matching."""
    p = pred_bin > 0
    g = gt_bin > 0
    vox_vol = float(spacing[0] * spacing[1] * spacing[2])

    inter_total = int(np.count_nonzero(p & g))
    denom_total = int(np.count_nonzero(p)) + int(np.count_nonzero(g))
    case_dice = 1.0 if denom_total == 0 else (2.0 * inter_total / denom_total)

    gt_cc, n_gt = cc_label(g)
    pr_cc, n_pr = cc_label(p)
    gt_slices = find_objects(gt_cc) if n_gt > 0 else []
    pr_slices = find_objects(pr_cc) if n_pr > 0 else []

    gt_vols = {}
    for gid, slc in enumerate(gt_slices, start=1):
        if slc is not None:
            gt_vols[gid] = int(np.count_nonzero(gt_cc[slc] == gid)) * vox_vol

    pr_vols = {}
    for pid, slc in enumerate(pr_slices, start=1):
        if slc is not None:
            pr_vols[pid] = int(np.count_nonzero(pr_cc[slc] == pid)) * vox_vol

    # Compute candidate (iou, gid, pid) pairs efficiently inside each GT bbox
    pairs: List[Tuple[float, int, int]] = []
    for gid, slc in enumerate(gt_slices, start=1):
        if slc is None:
            continue
        sub_g = gt_cc[slc] == gid
        sub_p = pr_cc[slc]
        overlapping_pids = np.unique(sub_p[sub_g])
        for pid in overlapping_pids:
            if pid == 0:
                continue
            inter = int(np.count_nonzero(sub_g & (sub_p == pid)))
            if inter == 0:
                continue
            union_vox = (gt_vols[gid] / vox_vol) + (pr_vols[int(pid)] / vox_vol) - inter
            iou = inter / max(union_vox, 1.0)
            pairs.append((float(iou), gid, int(pid)))

    # Greedy 1-to-1 matching by descending IoU
    pairs.sort(key=lambda x: -x[0])
    matched_gt_50, matched_pr_50 = set(), set()
    matched_gt_0, matched_pr_0 = set(), set()
    gt_best_iou: Dict[int, float] = {gid: 0.0 for gid in gt_vols}

    for iou, gid, pid in pairs:
        if gid not in matched_gt_0 and pid not in matched_pr_0 and iou > 0.0:
            matched_gt_0.add(gid)
            matched_pr_0.add(pid)
            gt_best_iou[gid] = max(gt_best_iou[gid], iou)
        if gid not in matched_gt_50 and pid not in matched_pr_50 and iou > 0.5:
            matched_gt_50.add(gid)
            matched_pr_50.add(pid)

    lesions = [
        {
            "lesion_idx": gid,
            "volume_mm3": round(vol, 2),
            "size_bin": _bin_name(vol),
            "detected_iou_gt0": int(gid in matched_gt_0),
            "detected_iou_gt05": int(gid in matched_gt_50),
            "matched_iou": round(gt_best_iou[gid], 4),
        }
        for gid, vol in gt_vols.items()
    ]

    return {
        "case_dice": round(case_dice, 5),
        "n_gt": len(gt_vols),
        "n_pred": len(pr_vols),
        "tp_gt0": len(matched_gt_0),
        "fp_gt0": len(pr_vols) - len(matched_pr_0),
        "fn_gt0": len(gt_vols) - len(matched_gt_0),
        "tp_gt05": len(matched_gt_50),
        "fp_gt05": len(pr_vols) - len(matched_pr_50),
        "fn_gt05": len(gt_vols) - len(matched_gt_50),
        "lesions": lesions,
    }


def run_diagnostics(
    case_ids: Sequence[str],
    pred_dir: Path,
    gt_dir: Path,
    out_dir: Path,
) -> Dict[str, Any]:
    """Run size-stratified and per-center diagnostic analysis."""
    out_dir.mkdir(parents=True, exist_ok=True)
    case_records = []
    size_stats: Dict[str, Dict[str, int]] = {
        name: {"n_gt": 0, "det_gt0": 0, "det_gt05": 0} for name, _, _ in SIZE_BINS
    }
    center_dices: Dict[str, List[float]] = defaultdict(list)
    center_det: Dict[str, Dict[str, int]] = defaultdict(
        lambda: {"tp0": 0, "fp0": 0, "fn0": 0, "tp50": 0, "fp50": 0, "fn50": 0}
    )

    for cid in case_ids:
        gt_im = nib.load(str(gt_dir / f"{cid}.nii.gz"))
        pr_im = nib.load(str(pred_dir / f"{cid}.nii.gz"))
        spacing = tuple(float(z) for z in gt_im.header.get_zooms()[:3])
        res = evaluate_case_size_stratified(
            np.asarray(pr_im.dataobj), np.asarray(gt_im.dataobj), spacing=spacing
        )
        center = infer_center(cid)
        center_dices[center].append(res["case_dice"])
        cd = center_det[center]
        cd["tp0"] += res["tp_gt0"]
        cd["fp0"] += res["fp_gt0"]
        cd["fn0"] += res["fn_gt0"]
        cd["tp50"] += res["tp_gt05"]
        cd["fp50"] += res["fp_gt05"]
        cd["fn50"] += res["fn_gt05"]

        for l in res["lesions"]:
            st = size_stats[l["size_bin"]]
            st["n_gt"] += 1
            st["det_gt0"] += l["detected_iou_gt0"]
            st["det_gt05"] += l["detected_iou_gt05"]

        case_records.append(
            {
                "case_id": cid,
                "center": center,
                "case_dice": res["case_dice"],
                "n_gt": res["n_gt"],
                "n_pred": res["n_pred"],
                "tp_gt0": res["tp_gt0"],
                "fp_gt0": res["fp_gt0"],
                "fn_gt0": res["fn_gt0"],
                "tp_gt05": res["tp_gt05"],
                "fp_gt05": res["fp_gt05"],
                "fn_gt05": res["fn_gt05"],
            }
        )

    # Save per-case table
    with open(out_dir / "diagnostic_per_case.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(case_records[0].keys()))
        writer.writeheader()
        writer.writerows(case_records)

    size_summary = {}
    for name, st in size_stats.items():
        n = st["n_gt"]
        size_summary[name] = {
            "n_lesions": n,
            "recall_iou_gt0": round(st["det_gt0"] / n, 4) if n else 0.0,
            "recall_iou_gt05": round(st["det_gt05"] / n, 4) if n else 0.0,
        }

    center_summary = {}
    for c, dices in sorted(center_dices.items()):
        cd = center_det[c]
        center_summary[c] = {
            "n_cases": len(dices),
            "mean_case_dice": round(float(np.mean(dices)), 4),
            "median_case_dice": round(float(np.median(dices)), 4),
            "prec_gt05": round(cd["tp50"] / max(cd["tp50"] + cd["fp50"], 1), 4),
            "rec_gt05": round(cd["tp50"] / max(cd["tp50"] + cd["fn50"], 1), 4),
            "prec_gt0": round(cd["tp0"] / max(cd["tp0"] + cd["fp0"], 1), 4),
            "rec_gt0": round(cd["tp0"] / max(cd["tp0"] + cd["fn0"], 1), 4),
        }

    summary = {"size_stratified_recall": size_summary, "by_center": center_summary}
    with open(out_dir / "diagnostics_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


def paired_bootstrap_ci(
    baseline_scores: Sequence[float],
    proposed_scores: Sequence[float],
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, float]:
    """Paired patient-level bootstrap 95% CI and Wilcoxon signed-rank p-value."""
    b = np.asarray(baseline_scores, dtype=np.float64)
    p = np.asarray(proposed_scores, dtype=np.float64)
    if b.shape != p.shape or b.size == 0:
        raise ValueError("baseline_scores and proposed_scores must be non-empty arrays of identical shape.")

    diffs = p - b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diffs), size=(n_boot, len(diffs)))
    boot_means = diffs[idx].mean(axis=1)

    p_val = 1.0
    if np.any(diffs != 0):
        _, p_val = wilcoxon(p, b, zero_method="wilcox")

    return {
        "n_cases": int(len(diffs)),
        "baseline_mean": round(float(b.mean()), 5),
        "proposed_mean": round(float(p.mean()), 5),
        "mean_diff": round(float(diffs.mean()), 5),
        "ci95_low": round(float(np.percentile(boot_means, 2.5)), 5),
        "ci95_high": round(float(np.percentile(boot_means, 97.5)), 5),
        "wilcoxon_p": round(float(p_val), 6),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run size-stratified & per-center diagnostics.")
    parser.add_argument("--splits-json", type=Path, required=True)
    parser.add_argument("--fold", type=int, default=None)
    parser.add_argument("--pred-dir", type=Path, required=True)
    parser.add_argument("--gt-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    with open(args.splits_json, "r", encoding="utf-8") as f:
        splits = json.load(f)
    case_ids = splits[args.fold]["val"] if args.fold is not None else [c for s in splits for c in s["val"]]
    summary = run_diagnostics(case_ids, args.pred_dir, args.gt_dir, args.out_dir)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
