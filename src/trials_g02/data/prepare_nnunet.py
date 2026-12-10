"""Prepare nnU-Net v2 raw datasets from read-only TriALS Task 1 portal venous CT data.

Strictly 100% from-scratch (zero external datasets, zero external pretrained models):
- `raw` (Dataset501_TriALS_Venous):
    1-channel native HU CT ("CT" normalization) -> raw-HU backbone family (B0, B1, B2_ResEncL, M5_ResEncL_raw_*).
- `multiwindow` (Dataset502_TriALS_Venous_MW):
    3-channel physically windowed CT in [0, 1] ("noNorm") -> zero fold-leakage multi-window family (M1-M5_ResEncL_b05).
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
from .windowing import DEFAULT_WINDOWS, apply_multi_window


DATASET_NAMES: Dict[str, str] = {
    "raw": "Dataset501_TriALS_Venous",
    "multiwindow": "Dataset502_TriALS_Venous_MW",
}


def _save_nifti(data: np.ndarray, ref_img: nib.Nifti1Image, out_path: Path) -> None:
    hdr = ref_img.header.copy()
    hdr.set_data_dtype(data.dtype)
    nib.save(nib.Nifti1Image(data, ref_img.affine.copy(), hdr), str(out_path))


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
    overwrite: bool,
) -> Tuple[str, bool]:
    img_src = trials_root / "imagesTr" / cid / f"{cid}_venous.nii.gz"
    lbl_src = trials_root / "labelsTr" / cid / f"{cid}_venous.nii.gz"
    if not img_src.exists() or not lbl_src.exists():
        raise FileNotFoundError(f"Missing venous pair for {cid}: {img_src}, {lbl_src}")

    n_ch = 1 if mode == "raw" else 3
    expected_outs = [images_tr / f"{cid}_{ch:04d}.nii.gz" for ch in range(n_ch)] + [labels_tr / f"{cid}.nii.gz"]
    if not overwrite and all(p.exists() and p.stat().st_size > 0 for p in expected_outs):
        return cid, True

    im = nib.load(str(img_src))
    lb = nib.load(str(lbl_src))
    lbl_arr = np.asarray(lb.dataobj)
    if not _is_binary_label(lbl_arr):
        unique_vals = sorted(set(np.unique(lbl_arr).tolist()))
        raise ValueError(f"{cid}: expected binary {{0, 1}} label, got {unique_vals}")
    lbl_u8 = lbl_arr.astype(np.uint8, copy=False)

    if mode == "raw":
        shutil.copy2(img_src, images_tr / f"{cid}_0000.nii.gz")
        _save_nifti(lbl_u8, lb, labels_tr / f"{cid}.nii.gz")
    else:
        hu = np.asarray(im.dataobj, dtype=np.float32)
        mw = apply_multi_window(hu, DEFAULT_WINDOWS)  # (3, X, Y, Z) in [0, 1]
        for ch in range(mw.shape[0]):
            _save_nifti(mw[ch], im, images_tr / f"{cid}_{ch:04d}.nii.gz")
        _save_nifti(lbl_u8, lb, labels_tr / f"{cid}.nii.gz")

    return cid, False


def prepare_dataset(
    trials_root: Path,
    nnunet_raw_dir: Path,
    mode: str = "multiwindow",
    limit: Optional[int] = None,
    workers: int = 1,
    overwrite: bool = False,
) -> Path:
    if mode not in DATASET_NAMES:
        raise ValueError(f"Unknown mode '{mode}'. Choose from {list(DATASET_NAMES)}.")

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
    if workers <= 1 or len(case_ids) <= 1:
        for idx, cid in enumerate(case_ids, start=1):
            _, was_skipped = _prepare_single_case(cid, trials_root, images_tr, labels_tr, mode, overwrite)
            skipped += int(was_skipped)
            if idx % 10 == 0 or idx == len(case_ids):
                print(f"[{mode}] Prepared {idx}/{len(case_ids)} cases (skipped={skipped}) -> {ds_dir}", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = [
                ex.submit(_prepare_single_case, cid, trials_root, images_tr, labels_tr, mode, overwrite)
                for cid in case_ids
            ]
            for idx, fut in enumerate(as_completed(futs), start=1):
                _, was_skipped = fut.result()
                skipped += int(was_skipped)
                if idx % 10 == 0 or idx == len(case_ids):
                    print(f"[{mode}] Prepared {idx}/{len(case_ids)} cases (skipped={skipped}) -> {ds_dir}", flush=True)

    channel_names = {"0": "CT"} if mode == "raw" else {"0": "noNorm", "1": "noNorm", "2": "noNorm"}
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
    parser = argparse.ArgumentParser(description="Prepare pure from-scratch nnU-Net v2 raw datasets from TriALS.")
    parser.add_argument("--trials-dir", type=Path, required=True, help="Read-only Dataset_TriALS directory.")
    parser.add_argument("--nnunet-raw", type=Path, required=True, help="Target nnUNet_raw directory.")
    parser.add_argument("--mode", choices=list(DATASET_NAMES), default="multiwindow")
    parser.add_argument("--limit", type=int, default=None, help="Optional cap for quick smoke test.")
    parser.add_argument("--workers", type=int, default=8, help="Parallel worker processes (default: 8).")
    parser.add_argument("--overwrite", action="store_true", help="Re-generate existing output NIfTI files.")
    args = parser.parse_args()

    prepare_dataset(
        trials_root=args.trials_dir,
        nnunet_raw_dir=args.nnunet_raw,
        mode=args.mode,
        limit=args.limit,
        workers=args.workers,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()
