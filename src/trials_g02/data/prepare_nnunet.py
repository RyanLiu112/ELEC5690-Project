"""Prepare nnU-Net v2 raw datasets from read-only TriALS Task 1 data.

Supports three clean dataset configurations:
- `raw` (Dataset501_TriALS_Venous):
    1-channel native HU CT ("CT" normalization) -> standard nnU-Net v2 baseline (B0/B1).
- `multiwindow` (Dataset502_TriALS_Venous_MW):
    3-channel physically windowed CT in [0, 1] ("noNorm") -> zero fold-leakage Track A (M1-M4).
- `multiwindow_liver` (Dataset503_TriALS_Venous_MW_LiverSDM):
    4-channel (3 MW + Liver Signed Distance Map, optional liver bbox crop) -> Track B.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import argparse
import json
import shutil
from pathlib import Path
from typing import Dict, Optional, Tuple

import nibabel as nib
import numpy as np

from .audit import discover_cases, resolve_dataset_root
from .liver_roi import compute_liver_bbox, compute_liver_sdm, crop_to_bbox
from .windowing import DEFAULT_WINDOWS, apply_multi_window


DATASET_NAMES: Dict[str, str] = {
    "raw": "Dataset501_TriALS_Venous",
    "multiwindow": "Dataset502_TriALS_Venous_MW",
    "multiwindow_liver": "Dataset503_TriALS_Venous_MW_LiverSDM",
    "raw_liver": "Dataset504_TriALS_Venous_Raw_LiverCrop",
}


def _save_cropped_nifti(
    data: np.ndarray,
    ref_img: nib.Nifti1Image,
    out_path: Path,
    bbox: Optional[tuple] = None,
) -> None:
    affine = ref_img.affine.copy()
    if bbox is not None:
        offset = np.array([bbox[0].start, bbox[1].start, bbox[2].start, 1.0], dtype=np.float64)
        affine[:3, 3] = (ref_img.affine @ offset)[:3]
    hdr = ref_img.header.copy()
    hdr.set_data_dtype(data.dtype)
    nib.save(nib.Nifti1Image(data, affine, hdr), str(out_path))


def _is_binary_label(arr: np.ndarray) -> bool:
    if arr.dtype == np.uint8:
        counts = np.bincount(arr.ravel())
        return len(counts) <= 2
    mn = float(arr.min())
    mx = float(arr.max())
    if mn < 0.0 or mx > 1.0:
        return False
    return bool(np.all((arr == 0) | (arr == 1)))


def _prepare_single_case(
    cid: str,
    trials_root: Path,
    images_tr: Path,
    labels_tr: Path,
    mode: str,
    liver_mask_dir: Optional[Path],
    crop_liver: bool,
    margin_mm: float,
    overwrite: bool,
) -> Tuple[str, bool, Optional[dict]]:
    img_src = trials_root / "imagesTr" / cid / f"{cid}_venous.nii.gz"
    lbl_src = trials_root / "labelsTr" / cid / f"{cid}_venous.nii.gz"
    if not img_src.exists() or not lbl_src.exists():
        raise FileNotFoundError(f"Missing venous pair for {cid}: {img_src}, {lbl_src}")

    n_ch = 1 if mode in ("raw", "raw_liver") else (3 if mode == "multiwindow" else 4)
    expected_outs = [images_tr / f"{cid}_{ch:04d}.nii.gz" for ch in range(n_ch)] + [labels_tr / f"{cid}.nii.gz"]
    if not overwrite and all(p.exists() and p.stat().st_size > 0 for p in expected_outs):
        if mode in ("multiwindow_liver", "raw_liver") and crop_liver and liver_mask_dir is not None:
            im_hdr = nib.load(str(img_src))
            lm_arr = np.asarray(nib.load(str(liver_mask_dir / f"{cid}.nii.gz")).dataobj)
            spacing = tuple(float(z) for z in im_hdr.header.get_zooms()[:3])
            bb = compute_liver_bbox(lm_arr, spacing, margin_mm=margin_mm)
            return cid, True, {
                "full_shape": list(im_hdr.shape[:3]),
                "bbox": [[s.start, s.stop] for s in bb],
                "margin_mm": float(margin_mm),
            }
        return cid, True, None

    im = nib.load(str(img_src))
    lb = nib.load(str(lbl_src))
    lbl_arr = np.asarray(lb.dataobj)
    if not _is_binary_label(lbl_arr):
        unique_vals = sorted(set(np.unique(lbl_arr).tolist()))
        raise ValueError(f"{cid}: expected binary {{0, 1}} label, got {unique_vals}")
    lbl_u8 = lbl_arr.astype(np.uint8, copy=False)
    bbox_meta = None

    if mode == "raw":
        shutil.copy2(img_src, images_tr / f"{cid}_0000.nii.gz")
        _save_cropped_nifti(lbl_u8, lb, labels_tr / f"{cid}.nii.gz")
    elif mode == "raw_liver":
        assert liver_mask_dir is not None
        lm_path = liver_mask_dir / f"{cid}.nii.gz"
        if not lm_path.exists():
            raise FileNotFoundError(f"Missing liver mask: {lm_path}")
        hu = np.asarray(im.dataobj, dtype=np.float32)
        lm_arr = np.asarray(nib.load(str(lm_path)).dataobj)
        spacing = tuple(float(z) for z in im.header.get_zooms()[:3])
        bbox = None
        if crop_liver:
            bbox = compute_liver_bbox(lm_arr, spacing, margin_mm=margin_mm)
            bbox_meta = {
                "full_shape": list(hu.shape[:3]),
                "bbox": [[s.start, s.stop] for s in bbox],
                "margin_mm": float(margin_mm),
            }
            hu = crop_to_bbox(hu, bbox)
            lbl_u8 = crop_to_bbox(lbl_u8, bbox)
        _save_cropped_nifti(hu, im, images_tr / f"{cid}_0000.nii.gz", bbox=bbox)
        _save_cropped_nifti(lbl_u8, lb, labels_tr / f"{cid}.nii.gz", bbox=bbox)
    else:
        hu = np.asarray(im.dataobj, dtype=np.float32)
        mw = apply_multi_window(hu, DEFAULT_WINDOWS)  # (3, X, Y, Z) in [0, 1]
        bbox = None

        if mode == "multiwindow_liver":
            assert liver_mask_dir is not None
            lm_path = liver_mask_dir / f"{cid}.nii.gz"
            if not lm_path.exists():
                raise FileNotFoundError(f"Missing liver mask: {lm_path}")
            lm_arr = np.asarray(nib.load(str(lm_path)).dataobj)
            spacing = tuple(float(z) for z in im.header.get_zooms()[:3])
            sdm = compute_liver_sdm(lm_arr, spacing)
            if crop_liver:
                bbox = compute_liver_bbox(lm_arr, spacing, margin_mm=margin_mm)
                bbox_meta = {
                    "full_shape": list(hu.shape[:3]),
                    "bbox": [[s.start, s.stop] for s in bbox],
                    "margin_mm": float(margin_mm),
                }
                mw = crop_to_bbox(mw, bbox)
                sdm = crop_to_bbox(sdm, bbox)
                lbl_u8 = crop_to_bbox(lbl_u8, bbox)
            _save_cropped_nifti(sdm, im, images_tr / f"{cid}_0003.nii.gz", bbox=bbox)

        for ch in range(mw.shape[0]):
            _save_cropped_nifti(mw[ch], im, images_tr / f"{cid}_{ch:04d}.nii.gz", bbox=bbox)
        _save_cropped_nifti(lbl_u8, lb, labels_tr / f"{cid}.nii.gz", bbox=bbox)

    return cid, False, bbox_meta


def prepare_dataset(
    trials_root: Path,
    nnunet_raw_dir: Path,
    mode: str = "multiwindow",
    liver_mask_dir: Optional[Path] = None,
    crop_liver: bool = False,
    margin_mm: float = 15.0,
    limit: Optional[int] = None,
    workers: int = 1,
    overwrite: bool = False,
) -> Path:
    if mode not in DATASET_NAMES:
        raise ValueError(f"Unknown mode '{mode}'. Choose from {list(DATASET_NAMES)}.")
    if mode in ("multiwindow_liver", "raw_liver") and liver_mask_dir is None:
        raise ValueError(f"--liver-mask-dir is required for mode='{mode}'.")

    trials_root = resolve_dataset_root(trials_root)
    ds_name = DATASET_NAMES[mode]
    ds_dir = nnunet_raw_dir / ds_name
    images_tr = ds_dir / "imagesTr"
    labels_tr = ds_dir / "labelsTr"
    images_tr.mkdir(parents=True, exist_ok=True)
    labels_tr.mkdir(parents=True, exist_ok=True)

    case_ids = discover_cases(trials_root)
    if limit is not None:
        case_ids = case_ids[:limit]

    skipped = 0
    bboxes: Dict[str, dict] = {}
    if workers <= 1 or len(case_ids) <= 1:
        for idx, cid in enumerate(case_ids, start=1):
            c_out, was_skipped, bmeta = _prepare_single_case(
                cid, trials_root, images_tr, labels_tr, mode, liver_mask_dir, crop_liver, margin_mm, overwrite
            )
            if bmeta is not None:
                bboxes[c_out] = bmeta
            skipped += int(was_skipped)
            if idx % 10 == 0 or idx == len(case_ids):
                print(f"[{mode}] Prepared {idx}/{len(case_ids)} cases (skipped={skipped}) -> {ds_dir}", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = [
                ex.submit(
                    _prepare_single_case,
                    cid, trials_root, images_tr, labels_tr, mode, liver_mask_dir, crop_liver, margin_mm, overwrite,
                )
                for cid in case_ids
            ]
            for idx, fut in enumerate(as_completed(futs), start=1):
                c_out, was_skipped, bmeta = fut.result()
                if bmeta is not None:
                    bboxes[c_out] = bmeta
                skipped += int(was_skipped)
                if idx % 10 == 0 or idx == len(case_ids):
                    print(f"[{mode}] Prepared {idx}/{len(case_ids)} cases (skipped={skipped}) -> {ds_dir}", flush=True)

    if bboxes:
        with open(ds_dir / "liver_bboxes.json", "w", encoding="utf-8") as bf:
            json.dump(dict(sorted(bboxes.items())), bf, indent=2)

    if mode in ("raw", "raw_liver"):
        channel_names = {"0": "CT"}
    elif mode == "multiwindow":
        channel_names = {"0": "noNorm", "1": "noNorm", "2": "noNorm"}
    else:
        channel_names = {"0": "noNorm", "1": "noNorm", "2": "noNorm", "3": "noNorm"}

    dataset_json = {
        "channel_names": channel_names,
        "labels": {"background": 0, "lesion": 1},
        "numTraining": len(case_ids),
        "file_ending": ".nii.gz",
        "overwrite_image_reader_writer": "SimpleITKIO",
    }
    with open(ds_dir / "dataset.json", "w", encoding="utf-8") as f:
        json.dump(dataset_json, f, indent=2)

    return ds_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare nnU-Net v2 raw datasets from TriALS.")
    parser.add_argument("--trials-dir", type=Path, required=True, help="Read-only Dataset_TriALS directory.")
    parser.add_argument("--nnunet-raw", type=Path, required=True, help="Target nnUNet_raw directory.")
    parser.add_argument("--mode", choices=list(DATASET_NAMES), default="multiwindow")
    parser.add_argument("--liver-mask-dir", type=Path, default=None, help="Directory with <case_id>.nii.gz liver masks (Track B).")
    parser.add_argument("--crop-liver", action="store_true", help="Crop to liver bbox + margin_mm (Track B).")
    parser.add_argument("--margin-mm", type=float, default=15.0)
    parser.add_argument("--limit", type=int, default=None, help="Optional cap for quick smoke test.")
    parser.add_argument("--workers", type=int, default=8, help="Parallel worker processes (default: 8).")
    parser.add_argument("--overwrite", action="store_true", help="Re-generate existing output NIfTI files.")
    args = parser.parse_args()

    prepare_dataset(
        trials_root=args.trials_dir,
        nnunet_raw_dir=args.nnunet_raw,
        mode=args.mode,
        liver_mask_dir=args.liver_mask_dir,
        crop_liver=args.crop_liver,
        margin_mm=args.margin_mm,
        limit=args.limit,
        workers=args.workers,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()
