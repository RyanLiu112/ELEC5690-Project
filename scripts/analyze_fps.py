"""False-positive component error analysis for TriALS Task 1 predictions.

Characterizes every predicted 6-connected component (TP IoU>0.5, borderline 0<IoU<=0.5,
and pure FP IoU=0) by:
- Physical volume (mm^3) bucket (<15, 15-50, 50-150, 150-500, >=500)
- Axial slice span (z_span: 1, 2, >=3)
- Peak foreground probability (<0.70, 0.70-0.85, 0.85-0.95, >=0.95)
- Mean foreground probability
- Distance (mm) to nearest GT foreground voxel (satellite <5mm, perilesional 5-30mm,
  nearby 30-100mm, distant >=100mm, or empty_gt_case)
Split by center (Egypt vs China) to diagnose precision bottlenecks for CVPR reporting.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from typing import Any, Dict, List, Sequence

import nibabel as nib
import numpy as np
from scipy.ndimage import find_objects, label as cc_label
from scipy.spatial import cKDTree

from trials_g02.data.audit import infer_center
from trials_g02.postprocess.calibrate import load_prob_volume


def _vol_bucket(v: float) -> str:
    if v < 15.0:
        return "<15"
    if v < 50.0:
        return "15-50"
    if v < 150.0:
        return "50-150"
    if v < 500.0:
        return "150-500"
    return ">=500"


def _prob_bucket(p: float) -> str:
    if p < 0.70:
        return "<0.70"
    if p < 0.85:
        return "0.70-0.85"
    if p < 0.95:
        return "0.85-0.95"
    return ">=0.95"


def _dist_bucket(d: float) -> str:
    if d < 0:
        return "empty_gt_case"
    if d < 5.0:
        return "satellite(<5mm)"
    if d < 30.0:
        return "perilesional(5-30mm)"
    if d < 100.0:
        return "nearby(30-100mm)"
    return "distant(>=100mm)"


def analyze_fps(
    case_ids: Sequence[str],
    prob_dir: Path,
    gt_dir: Path,
    threshold: float = 0.5,
) -> Dict[str, Any]:
    rows: List[Dict[str, Any]] = []
    for cid in case_ids:
        gt_im = nib.load(str(gt_dir / f"{cid}.nii.gz"))
        spacing = np.array([float(z) for z in gt_im.header.get_zooms()[:3]], dtype=np.float64)
        vox_vol = float(np.prod(spacing))
        gt_bin = np.asarray(gt_im.dataobj) == 1

        p_path = prob_dir / f"{cid}.npz"
        if not p_path.exists():
            p_path = prob_dir / f"{cid}.nii.gz"
        probs = load_prob_volume(p_path)
        pred_bin = probs >= threshold

        pr_cc, n_pr = cc_label(pred_bin)
        if n_pr == 0:
            continue
        gt_cc, n_gt = cc_label(gt_bin)

        gt_tree = None
        if n_gt > 0:
            # Subsample surface/foreground coords for instant nearest-distance queries on huge tumors
            gx, gy, gz = np.nonzero(gt_bin)
            step = max(1, len(gx) // 80000)
            gt_pts = np.stack([gx[::step], gy[::step], gz[::step]], axis=1) * spacing
            gt_tree = cKDTree(gt_pts)

        gt_counts = np.bincount(gt_cc.ravel()) if n_gt > 0 else np.zeros(1, dtype=np.int64)
        center = infer_center(cid)
        slices = find_objects(pr_cc)
        for pid, slc in enumerate(slices, start=1):
            if slc is None:
                continue
            sub_p = pr_cc[slc] == pid
            pv = int(np.count_nonzero(sub_p))
            vol_mm3 = pv * vox_vol
            z_span = int(slc[2].stop - slc[2].start)
            sub_probs = probs[slc][sub_p]
            peak_p = float(sub_probs.max())
            mean_p = float(sub_probs.mean())
            n_ge_085 = int(np.count_nonzero(sub_probs >= 0.85))

            best_iou = 0.0
            if n_gt > 0:
                sub_g = gt_cc[slc]
                ov_ids = np.unique(sub_g[sub_p])
                for gid in ov_ids:
                    if gid == 0:
                        continue
                    inter = int(np.count_nonzero(sub_p & (sub_g == gid)))
                    union = pv + int(gt_counts[gid]) - inter
                    if union > 0:
                        best_iou = max(best_iou, inter / union)

            if best_iou > 0.5:
                kind = "TP_gt05"
                dist_mm = 0.0
            elif best_iou > 0.0:
                kind = "borderline_0_05"
                dist_mm = 0.0
            else:
                kind = "FP_zero_overlap"
                if gt_tree is None:
                    dist_mm = -1.0
                else:
                    px, py, pz = np.nonzero(sub_p)
                    step = max(1, len(px) // 2000)
                    pts = np.stack(
                        [px[::step] + slc[0].start, py[::step] + slc[1].start, pz[::step] + slc[2].start],
                        axis=1,
                    ) * spacing
                    dists, _ = gt_tree.query(pts, k=1)
                    dist_mm = float(np.min(dists))

            rows.append(
                {
                    "case_id": cid,
                    "center": center,
                    "kind": kind,
                    "voxels": pv,
                    "vol_mm3": round(vol_mm3, 2),
                    "z_span": z_span,
                    "peak_prob": round(peak_p, 4),
                    "mean_prob": round(mean_p, 4),
                    "n_vox_ge_085": n_ge_085,
                    "best_iou": round(best_iou, 4),
                    "dist_to_gt_mm": round(dist_mm, 2),
                }
            )

    def _summarize(subset: List[Dict[str, Any]]) -> Dict[str, Any]:
        fps = [r for r in subset if r["kind"] == "FP_zero_overlap"]
        bdr = [r for r in subset if r["kind"] == "borderline_0_05"]
        tps = [r for r in subset if r["kind"] == "TP_gt05"]
        return {
            "n_components": len(subset),
            "n_TP_gt05": len(tps),
            "n_borderline_0_05": len(bdr),
            "n_FP_zero_overlap": len(fps),
            "fp_vol_buckets": dict(Counter(_vol_bucket(r["vol_mm3"]) for r in fps)),
            "fp_z_span": dict(Counter("1" if r["z_span"] == 1 else ("2" if r["z_span"] == 2 else ">=3") for r in fps)),
            "fp_peak_prob": dict(Counter(_prob_bucket(r["peak_prob"]) for r in fps)),
            "fp_dist_to_gt": dict(Counter(_dist_bucket(r["dist_to_gt_mm"]) for r in fps)),
            "fp_median_vol_mm3": round(float(np.median([r["vol_mm3"] for r in fps])), 1) if fps else 0.0,
            "fp_median_peak_prob": round(float(np.median([r["peak_prob"] for r in fps])), 3) if fps else 0.0,
            "tp_min_vol_mm3": round(float(min(r["vol_mm3"] for r in tps)), 1) if tps else 0.0,
            "tp_min_peak_prob": round(float(min(r["peak_prob"] for r in tps)), 3) if tps else 0.0,
            "tp_min_z_span": int(min(r["z_span"] for r in tps)) if tps else 0,
            "borderline_ious_top15": sorted([r["best_iou"] for r in bdr], reverse=True)[:15],
        }

    by_center: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_center[r["center"]].append(r)

    return {
        "threshold": threshold,
        "overall": _summarize(rows),
        "by_center": {c: _summarize(sub) for c, sub in sorted(by_center.items())},
        "components": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze predicted FP components vs TP components.")
    parser.add_argument("--prob-dir", type=Path, required=True)
    parser.add_argument("--gt-dir", type=Path, required=True)
    parser.add_argument("--splits-json", type=Path, required=True)
    parser.add_argument("--fold", type=int, default=None)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    splits = json.loads(args.splits_json.read_text(encoding="utf-8"))
    case_ids = splits[args.fold]["val"] if args.fold is not None else [c for s in splits for c in s["val"]]
    res = analyze_fps(case_ids, args.prob_dir, args.gt_dir, threshold=args.threshold)
    compact = {k: v for k, v in res.items() if k != "components"}
    print(json.dumps(compact, indent=2))
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
