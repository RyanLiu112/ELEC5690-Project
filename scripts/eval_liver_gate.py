"""Audit TotalSegmentator liver-mask lesion coverage & run zero-retraining extra-hepatic FP gate.

Uses isotropic physical-mm component-touch gating: a predicted 6-connected component is kept
in FULL if ANY of its voxels lies within `dilate_mm` of the predicted liver mask (preserving
exophytic / subcapsular tumors intact while eliminating detached spleen/kidney/bowel FPs!).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import nibabel as nib
import numpy as np
from scipy.ndimage import distance_transform_edt, label as cc_label

from trials_g02.data.liver_roi import compute_liver_bbox
from trials_g02.eval.official_eval import run_official_eval


def _fast_dist_to_liver_mm(
    liver_mask: np.ndarray,
    spacing: Tuple[float, float, float],
    ds_factor: int = 2,
) -> Tuple[np.ndarray, Tuple[float, float, float]]:
    """Compute approximate physical distance (mm) outside liver quickly via 2x downsampling."""
    lm = liver_mask > 0
    if not np.any(lm):
        return np.full(liver_mask.shape, 999.0, dtype=np.float32), spacing
    if ds_factor <= 1 or min(lm.shape) < 32:
        return distance_transform_edt(~lm, sampling=spacing).astype(np.float32), spacing
    sub = lm[::ds_factor, ::ds_factor, ::ds_factor]
    sub_sp = tuple(float(s) * ds_factor for s in spacing)
    sub_dist = distance_transform_edt(~sub, sampling=sub_sp).astype(np.float32)
    return sub_dist, sub_sp


def component_liver_gate(
    pred_mask: np.ndarray,
    liver_mask: np.ndarray,
    spacing: Tuple[float, float, float],
    dilate_mm: float = 15.0,
    ds_factor: int = 2,
) -> Tuple[np.ndarray, int, int]:
    """Keep any 6-connected pred CC touching within `dilate_mm` of `liver_mask`."""
    pm = (pred_mask > 0).astype(np.uint8)
    if not np.any(pm) or not np.any(liver_mask > 0):
        return pm, 0, 0
    comp, n_comp = cc_label(pm)
    sub_dist, _ = _fast_dist_to_liver_mm(liver_mask, spacing, ds_factor=ds_factor)
    sx, sy, sz = sub_dist.shape
    keep = np.zeros(n_comp + 1, dtype=bool)
    kept_n = 0
    for cid in range(1, n_comp + 1):
        xs, ys, zs = np.nonzero(comp == cid)
        ix = np.minimum(xs // ds_factor, sx - 1)
        iy = np.minimum(ys // ds_factor, sy - 1)
        iz = np.minimum(zs // ds_factor, sz - 1)
        if float(sub_dist[ix, iy, iz].min()) <= dilate_mm:
            keep[cid] = True
            kept_n += 1
    out = keep[comp].astype(np.uint8)
    return out, n_comp, kept_n


def audit_coverage(case_ids: List[str], gt_dir: Path, liver_dir: Path, out_json: Path) -> None:
    margins = [0.0, 5.0, 10.0, 15.0, 20.0, 25.0]
    bbox_margins = [15.0, 20.0, 25.0, 30.0]
    total_lesions = 0
    touch_hits = {m: 0 for m in margins}
    bbox_vox_total = 0
    bbox_vox_hits = {m: 0 for m in bbox_margins}
    missed_detail = []

    for cid in case_ids:
        gt_img = nib.load(str(gt_dir / f"{cid}.nii.gz"))
        gt = (np.asarray(gt_img.dataobj) > 0).astype(np.uint8)
        if not np.any(gt):
            continue
        lm = (np.asarray(nib.load(str(liver_dir / f"{cid}.nii.gz")).dataobj) > 0)
        sp = tuple(float(z) for z in gt_img.header.get_zooms()[:3])
        sub_dist, _ = _fast_dist_to_liver_mm(lm, sp, ds_factor=2)
        sx, sy, sz = sub_dist.shape
        comp, n_comp = cc_label(gt)
        total_lesions += n_comp
        bbox_vox_total += int(gt.sum())
        for bm in bbox_margins:
            bb = compute_liver_bbox(lm, sp, margin_mm=bm)
            bbox_vox_hits[bm] += int(gt[bb[0], bb[1], bb[2]].sum())
        for k in range(1, n_comp + 1):
            xs, ys, zs = np.nonzero(comp == k)
            dmin = float(sub_dist[np.minimum(xs // 2, sx - 1), np.minimum(ys // 2, sy - 1), np.minimum(zs // 2, sz - 1)].min())
            for m in margins:
                if dmin <= m:
                    touch_hits[m] += 1
            if dmin > 10.0:
                missed_detail.append({"case": cid, "cc": k, "vox": int(len(xs)), "min_dist_mm": round(dmin, 2)})

    report = {
        "n_cases": len(case_ids),
        "total_lesions": total_lesions,
        "lesion_touch_recall": {f"{int(m)}mm": f"{touch_hits[m]}/{total_lesions} ({touch_hits[m]/max(total_lesions,1):.4f})" for m in margins},
        "bbox_voxel_recall": {f"{int(m)}mm": round(bbox_vox_hits[m] / max(bbox_vox_total, 1), 6) for m in bbox_margins},
        "lesions_gt10mm_from_liver": missed_detail,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("[Liver Coverage Audit]", json.dumps(report, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit liver mask coverage or apply component-touch liver gate.")
    parser.add_argument("--mode", choices=["audit", "gate"], required=True)
    parser.add_argument("--splits-json", type=Path, required=True)
    parser.add_argument("--fold", type=int, default=None)
    parser.add_argument("--gt-dir", type=Path, required=True)
    parser.add_argument("--liver-dir", type=Path, required=True)
    parser.add_argument("--pred-dir", type=Path, default=None)
    parser.add_argument("--dilate-mm", type=float, default=15.0)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    splits = json.loads(args.splits_json.read_text(encoding="utf-8"))
    case_ids = splits[args.fold]["val"] if args.fold is not None else [c for s in splits for c in s["val"]]

    if args.mode == "audit":
        audit_coverage(case_ids, args.gt_dir, args.liver_dir, args.out_dir / "liver_coverage_audit.json")
        return

    assert args.pred_dir is not None, "--pred-dir required for gate mode"
    gated_dir = args.out_dir / "preds_gated"
    gated_dir.mkdir(parents=True, exist_ok=True)
    tot_before = 0
    tot_after = 0
    for cid in case_ids:
        pm_img = nib.load(str(args.pred_dir / f"{cid}.nii.gz"))
        pm = np.asarray(pm_img.dataobj)
        lm = np.asarray(nib.load(str(args.liver_dir / f"{cid}.nii.gz")).dataobj)
        sp = tuple(float(z) for z in pm_img.header.get_zooms()[:3])
        gated, nb, na = component_liver_gate(pm, lm, sp, dilate_mm=args.dilate_mm)
        tot_before += nb
        tot_after += na
        hdr = pm_img.header.copy()
        hdr.set_data_dtype(np.uint8)
        nib.save(nib.Nifti1Image(gated, pm_img.affine, hdr), str(gated_dir / f"{cid}.nii.gz"))

    metrics = run_official_eval(
        case_ids=case_ids,
        pred_dir=gated_dir,
        gt_dir=args.gt_dir,
        metrics_dir=args.out_dir / "official",
    )
    meta = {"dilate_mm": args.dilate_mm, "ccs_before": tot_before, "ccs_after": tot_after, "ccs_dropped": tot_before - tot_after, "metrics": metrics}
    (args.out_dir / "gate_summary.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[LiverGate {args.dilate_mm:.0f}mm] {args.out_dir.name}: CCs {tot_before}->{tot_after} (-{tot_before-tot_after}) | " +
          ", ".join(f"{k}={v:.4f}" for k, v in metrics.items()), flush=True)


if __name__ == "__main__":
    main()
