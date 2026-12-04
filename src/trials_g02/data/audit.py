"""Fast, read-only auditor for the TriALS Task 1 venous-phase CT dataset.

Inspects all image/label pairs, geometry (shape, spacing, orientation, affine),
label integrity, 3D 6-connected lesion instances (physical volume in mm^3 and Z-span),
and center grouping (Egypt: ID < 200, China: ID >= 200).
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Tuple

import nibabel as nib
import numpy as np
from scipy.ndimage import find_objects, label as cc_label


def infer_center(case_id: str) -> str:
    """Infer clinical center from TriALS case ID (matches paper Table 1: 60 Egypt, 20 China)."""
    num = int(case_id.split("-")[1])
    return "egypt" if num < 200 else "china"


def size_bucket(vol_mm3: float) -> str:
    if vol_mm3 < 100.0:
        return "<100"
    if vol_mm3 < 1000.0:
        return "100-1k"
    if vol_mm3 < 10000.0:
        return "1k-10k"
    if vol_mm3 < 100000.0:
        return "10k-100k"
    return ">=100k"


def resolve_dataset_root(dataset_root: Path) -> Path:
    """Resolve either `.../TriALS` or `.../TriALS/Dataset_TriALS` to the folder containing `imagesTr`."""
    if (dataset_root / "imagesTr").is_dir():
        return dataset_root
    nested = dataset_root / "Dataset_TriALS"
    if (nested / "imagesTr").is_dir():
        return nested
    raise FileNotFoundError(
        f"Missing imagesTr directory under {dataset_root} (also checked {nested})"
    )


def discover_cases(dataset_root: Path) -> List[str]:
    root = resolve_dataset_root(dataset_root)
    images_dir = root / "imagesTr"
    ids = [
        p.name
        for p in images_dir.iterdir()
        if p.is_dir() and p.name.startswith("TriALS-")
    ]
    return sorted(ids, key=lambda s: int(s.split("-")[1]))


def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _fast_unique_ints(arr: np.ndarray) -> List[int]:
    """~50x faster than np.unique on large 3D integer mask volumes."""
    if arr.dtype == np.uint8:
        counts = np.bincount(arr.ravel())
        return [int(v) for v in np.flatnonzero(counts)]
    mn, mx = float(arr.min()), float(arr.max())
    if mn == 0.0 and mx <= 1.0 and np.all((arr == 0) | (arr == 1)):
        return [0, 1] if mx == 1.0 else [0]
    return [int(v) for v in np.unique(arr)]


def _tight_bbox_3d(mask: np.ndarray) -> Tuple[slice, slice, slice]:
    """Compute tight 3D bounding box of True voxels via fast axis projections."""
    xs = np.flatnonzero(mask.any(axis=(1, 2)))
    ys = np.flatnonzero(mask.any(axis=(0, 2)))
    zs = np.flatnonzero(mask.any(axis=(0, 1)))
    return (
        slice(int(xs[0]), int(xs[-1]) + 1),
        slice(int(ys[0]), int(ys[-1]) + 1),
        slice(int(zs[0]), int(zs[-1]) + 1),
    )


def _audit_single_case(args: Tuple[Path, str, bool]) -> Tuple[Dict[str, Any] | None, List[Dict[str, Any]], List[str]]:
    dataset_root, cid, compute_hu_stats = args
    anomalies: List[str] = []
    lesion_rows: List[Dict[str, Any]] = []

    img_path = dataset_root / "imagesTr" / cid / f"{cid}_venous.nii.gz"
    lbl_path = dataset_root / "labelsTr" / cid / f"{cid}_venous.nii.gz"
    if not img_path.exists() or not lbl_path.exists():
        anomalies.append(f"{cid}: missing file (img={img_path.exists()}, lbl={lbl_path.exists()})")
        return None, lesion_rows, anomalies

    im = nib.load(str(img_path))
    lb = nib.load(str(lbl_path))
    img_shape = tuple(int(x) for x in im.shape)
    lbl_shape = tuple(int(x) for x in lb.shape)
    spacing = tuple(float(z) for z in im.header.get_zooms()[:3])
    vox_vol = spacing[0] * spacing[1] * spacing[2]
    orient = "".join(nib.aff2axcodes(im.affine))
    affine_max_diff = float(np.max(np.abs(im.affine - lb.affine)))

    if img_shape != lbl_shape:
        anomalies.append(f"{cid}: shape mismatch img={img_shape} vs lbl={lbl_shape}")
    if affine_max_diff > 1e-3:
        anomalies.append(f"{cid}: affine diff={affine_max_diff:.4f}")

    lbl_arr = np.asarray(lb.dataobj)
    unique_vals = _fast_unique_ints(lbl_arr)
    if not set(unique_vals).issubset({0, 1}):
        anomalies.append(f"{cid}: unexpected label values {unique_vals}")

    fg = lbl_arr == 1
    fg_voxels = int(np.count_nonzero(fg))
    center = infer_center(cid)

    case_vols: List[float] = []
    if fg_voxels > 0:
        # Crop to tight foreground bbox before 3D connected components (~60x speedup!)
        bbox = _tight_bbox_3d(fg)
        comp, n_lesions = cc_label(fg[bbox])  # 6-connectivity, matches official evaluate.py
        slices = find_objects(comp)
        for idx_c, slc in enumerate(slices, start=1):
            if slc is None:
                continue
            sub = comp[slc] == idx_c
            n_vox = int(np.count_nonzero(sub))
            vol_mm3 = n_vox * vox_vol
            z_span = int(slc[2].stop - slc[2].start)
            xy_diam_mm = float(
                max((slc[0].stop - slc[0].start) * spacing[0], (slc[1].stop - slc[1].start) * spacing[1])
            )
            case_vols.append(vol_mm3)
            lesion_rows.append(
                {
                    "case_id": cid,
                    "center": center,
                    "lesion_idx": idx_c,
                    "voxels": n_vox,
                    "volume_mm3": round(vol_mm3, 2),
                    "size_bucket": size_bucket(vol_mm3),
                    "z_span_slices": z_span,
                    "max_xy_mm": round(xy_diam_mm, 2),
                }
            )
    else:
        n_lesions = 0

    hu_info: Dict[str, Any] = {}
    if compute_hu_stats:
        im_arr = np.asarray(im.dataobj, dtype=np.float32)
        hu_info = {
            "hu_min": round(float(im_arr.min()), 1),
            "hu_p50": round(float(np.median(im_arr)), 1),
            "hu_p99": round(float(np.percentile(im_arr, 99)), 1),
            "hu_max": round(float(im_arr.max()), 1),
        }

    case_row = {
        "case_id": cid,
        "center": center,
        "shape_x": img_shape[0],
        "shape_y": img_shape[1],
        "shape_z": img_shape[2],
        "spacing_x": round(spacing[0], 4),
        "spacing_y": round(spacing[1], 4),
        "spacing_z": round(spacing[2], 4),
        "orientation": orient,
        "affine_max_diff": round(affine_max_diff, 6),
        "label_values": ",".join(map(str, unique_vals)),
        "num_lesions": n_lesions,
        "total_lesion_voxels": fg_voxels,
        "total_lesion_mm3": round(fg_voxels * vox_vol, 2),
        "min_lesion_mm3": round(min(case_vols), 2) if case_vols else 0.0,
        "max_lesion_mm3": round(max(case_vols), 2) if case_vols else 0.0,
        "has_small_lt100": int(any(v < 100.0 for v in case_vols)),
        "has_small_lt1000": int(any(v < 1000.0 for v in case_vols)),
        **hu_info,
    }
    return case_row, lesion_rows, anomalies


def audit_dataset(
    dataset_root: Path,
    out_dir: Path,
    compute_hu_stats: bool = False,
    workers: int = 8,
) -> Dict[str, Any]:
    """Run full read-only audit and save manifest CSVs + summary JSON."""
    dataset_root = resolve_dataset_root(dataset_root)
    out_dir.mkdir(parents=True, exist_ok=True)
    case_ids = discover_cases(dataset_root)

    case_rows: List[Dict[str, Any]] = []
    lesion_rows: List[Dict[str, Any]] = []
    anomalies: List[str] = []

    tasks = [(dataset_root, cid, compute_hu_stats) for cid in case_ids]
    if workers > 1 and len(tasks) > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            results = list(ex.map(_audit_single_case, tasks))
    else:
        results = [_audit_single_case(t) for t in tasks]

    for crow, lrows, anoms in results:
        if crow is not None:
            case_rows.append(crow)
        lesion_rows.extend(lrows)
        anomalies.extend(anoms)

    _write_csv(out_dir / "dataset_manifest.csv", case_rows)
    _write_csv(out_dir / "lesion_instances.csv", lesion_rows)

    vols = np.array([r["volume_mm3"] for r in lesion_rows], dtype=np.float64)
    vols_by_center: Dict[str, List[float]] = defaultdict(list)
    buckets_by_center: Dict[str, Counter] = defaultdict(Counter)
    for r in lesion_rows:
        vols_by_center[r["center"]].append(r["volume_mm3"])
        buckets_by_center[r["center"]][r["size_bucket"]] += 1

    depths_by_center: Dict[str, List[int]] = defaultdict(list)
    spacings_by_center: Dict[str, List[List[float]]] = defaultdict(list)
    for r in case_rows:
        depths_by_center[r["center"]].append(r["shape_z"])
        spacings_by_center[r["center"]].append([r["spacing_x"], r["spacing_y"], r["spacing_z"]])

    def _vol_stats(arr: np.ndarray) -> Dict[str, float]:
        if len(arr) == 0:
            return {}
        return {
            "min": round(float(arr.min()), 2),
            "p10": round(float(np.percentile(arr, 10)), 2),
            "p25": round(float(np.percentile(arr, 25)), 2),
            "median": round(float(np.median(arr)), 2),
            "p75": round(float(np.percentile(arr, 75)), 2),
            "p90": round(float(np.percentile(arr, 90)), 2),
            "max": round(float(arr.max()), 2),
        }

    all_sp = np.array([[r["spacing_x"], r["spacing_y"], r["spacing_z"]] for r in case_rows])
    summary: Dict[str, Any] = {
        "total_cases": len(case_rows),
        "cases_by_center": dict(Counter(r["center"] for r in case_rows)),
        "empty_label_cases": [r["case_id"] for r in case_rows if r["num_lesions"] == 0],
        "orientations": sorted({r["orientation"] for r in case_rows}),
        "label_value_sets": sorted({r["label_values"] for r in case_rows}),
        "total_lesions_6conn": len(lesion_rows),
        "lesions_by_center": dict(Counter(r["center"] for r in lesion_rows)),
        "lesion_volume_mm3": _vol_stats(vols),
        "lesion_volume_mm3_by_center": {
            c: _vol_stats(np.array(vs, dtype=np.float64)) for c, vs in sorted(vols_by_center.items())
        },
        "lesion_size_buckets": dict(Counter(r["size_bucket"] for r in lesion_rows)),
        "lesion_size_buckets_by_center": {
            c: dict(cnt) for c, cnt in sorted(buckets_by_center.items())
        },
        "z_span_distribution": {
            "z_span_eq_1": sum(1 for r in lesion_rows if r["z_span_slices"] == 1),
            "z_span_eq_2": sum(1 for r in lesion_rows if r["z_span_slices"] == 2),
            "z_span_ge_3": sum(1 for r in lesion_rows if r["z_span_slices"] >= 3),
        },
        "spacing_median_mm": [round(float(x), 4) for x in np.median(all_sp, axis=0)],
        "spacing_median_by_center_mm": {
            c: [round(float(x), 4) for x in np.median(np.array(sp), axis=0)]
            for c, sp in sorted(spacings_by_center.items())
        },
        "depth_slices_by_center": {
            c: {"min": min(ds), "median": int(np.median(ds)), "max": max(ds)}
            for c, ds in sorted(depths_by_center.items())
        },
        "anomalies": anomalies,
    }

    with open(out_dir / "audit_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit TriALS Task 1 venous-phase CT dataset.")
    parser.add_argument("--data-dir", type=Path, required=True, help="Path to Dataset_TriALS directory.")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for manifest CSVs & summary JSON.")
    parser.add_argument("--hu-stats", action="store_true", help="Also scan image intensities for HU min/p50/p99/max.")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    summary = audit_dataset(args.data_dir, args.out_dir, compute_hu_stats=args.hu_stats, workers=args.workers)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
