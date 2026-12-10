"""Optional Track B helper: Stage-1 Liver ROI cropping & Signed Distance Map (SDM).

Implements two complementary anatomical priors (used only if course policy permits
open-source organ localizers such as TotalSegmentator):
1. Reversible Liver Bounding-Box Cropping (+ physical mm margin): eliminates
   cross-center FOV depth shift (240 vs 711 slices) and speeds up inference 5-10x.
2. Liver Signed Distance Map (Anatomy-Guided Conditioning, Kim et al., ICLR 2026):
   encodes signed Euclidean distance to the hepatic capsule in [0, 1] as an extra
   channel so the network natively distinguishes intra-hepatic vs extra-hepatic structures.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Tuple

import nibabel as nib
import numpy as np
from scipy.ndimage import binary_dilation, distance_transform_edt, label as cc_label


def run_totalsegmentator_liver(
    input_nii: Path,
    output_mask_nii: Path,
    fast: bool = True,
    device: str = "gpu",
) -> Path:
    """Run TotalSegmentator to extract a binary liver mask (label 1)."""
    if shutil.which("TotalSegmentator") is None:
        raise RuntimeError(
            "TotalSegmentator CLI not found. Install with `pip install TotalSegmentator` "
            "or stick to Track A (zero external organ models)."
        )
    out_dir = output_mask_nii.parent / f"_ts_tmp_{input_nii.stem}"
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        "TotalSegmentator",
        "-i",
        str(input_nii),
        "-o",
        str(out_dir),
        "--roi_subset",
        "liver",
        "--device",
        device,
    ]
    if fast:
        cmd.append("--fast")
    subprocess.run(cmd, check=True)
    liver_file = out_dir / "liver.nii.gz"
    if not liver_file.exists():
        raise FileNotFoundError(f"Expected {liver_file} after TotalSegmentator run.")
    shutil.move(str(liver_file), str(output_mask_nii))
    shutil.rmtree(out_dir, ignore_errors=True)
    return output_mask_nii


def compute_liver_sdm(
    liver_mask: np.ndarray,
    spacing: Tuple[float, float, float],
    clip_mm: float = 50.0,
) -> np.ndarray:
    """Compute normalized liver Signed Distance Map in [0.0, 1.0].

    Values > 0.5 lie inside the liver parenchyma, 0.5 is the hepatic capsule,
    and values < 0.5 lie outside the liver (clipped at +/- clip_mm).
    """
    mask = liver_mask > 0
    if not np.any(mask):
        return np.zeros(liver_mask.shape, dtype=np.float32)

    dist_in = distance_transform_edt(mask, sampling=spacing)
    dist_out = distance_transform_edt(~mask, sampling=spacing)
    sdm_mm = np.where(mask, dist_in, -dist_out)
    sdm_clipped = np.clip(sdm_mm, -clip_mm, clip_mm)
    return ((sdm_clipped + clip_mm) / (2.0 * clip_mm)).astype(np.float32)


def compute_liver_bbox(
    liver_mask: np.ndarray,
    spacing: Tuple[float, float, float],
    margin_mm: float = 15.0,
) -> Tuple[slice, slice, slice]:
    """Compute a 3D bounding box around the liver expanded by margin_mm along each axis."""
    coords = np.argwhere(liver_mask > 0)
    if coords.size == 0:
        return tuple(slice(0, s) for s in liver_mask.shape)  # type: ignore[return-value]

    mins = coords.min(axis=0)
    maxs = coords.max(axis=0) + 1
    slices = []
    for axis in range(3):
        pad_vox = int(np.ceil(margin_mm / max(float(spacing[axis]), 1e-3)))
        lo = max(0, int(mins[axis]) - pad_vox)
        hi = min(int(liver_mask.shape[axis]), int(maxs[axis]) + pad_vox)
        slices.append(slice(lo, hi))
    return (slices[0], slices[1], slices[2])


def crop_to_bbox(volume: np.ndarray, bbox: Tuple[slice, slice, slice]) -> np.ndarray:
    """Crop a 3D (X, Y, Z) or 4D (C, X, Y, Z) array to bbox."""
    if volume.ndim == 3:
        return volume[bbox[0], bbox[1], bbox[2]]
    if volume.ndim == 4:
        return volume[:, bbox[0], bbox[1], bbox[2]]
    raise ValueError(f"Unsupported ndim={volume.ndim}")


def uncrop_from_bbox(
    cropped: np.ndarray,
    full_shape: Tuple[int, int, int],
    bbox: Tuple[slice, slice, slice],
) -> np.ndarray:
    """Restore a cropped 3D mask or probability map back to the full native volume grid."""
    out = np.zeros(full_shape, dtype=cropped.dtype)
    out[bbox[0], bbox[1], bbox[2]] = cropped
    return out


def gate_predictions_by_liver(
    pred_mask: np.ndarray,
    liver_mask: np.ndarray,
    spacing: Tuple[float, float, float],
    dilate_mm: float = 8.0,
) -> np.ndarray:
    """Suppress extra-hepatic false positives outside a dilated liver mask.

    Uses a conservative dilation (default 8 mm) so exophytic / subcapsular lesions
    protruding slightly beyond the liver contour are preserved.
    """
    if not np.any(liver_mask > 0):
        return pred_mask
    iters = max(1, int(round(dilate_mm / max(float(min(spacing)), 0.5))))
    allowed = binary_dilation(liver_mask > 0, iterations=iters)
    return (pred_mask * allowed).astype(pred_mask.dtype, copy=False)


def component_liver_gate(
    pred_mask: np.ndarray,
    liver_mask: np.ndarray,
    spacing: Tuple[float, float, float],
    dilate_mm: float = 10.0,
    ds_factor: int = 2,
) -> Tuple[np.ndarray, int, int]:
    """Keep any 6-connected predicted component touching within `dilate_mm` of `liver_mask`.

    Preserves exophytic/subcapsular hepatic tumors in full while eliminating detached
    extra-hepatic false positives (renal cysts, spleen, stomach, bowel, lung bases).
    """
    pm = (pred_mask > 0).astype(np.uint8)
    lm = liver_mask > 0
    if not np.any(pm) or not np.any(lm):
        return pm, 0, 0
    comp, n_comp = cc_label(pm)
    eff_ds = 1 if (ds_factor <= 1 or min(lm.shape) < 32) else int(ds_factor)
    if eff_ds == 1:
        sub_dist = distance_transform_edt(~lm, sampling=spacing).astype(np.float32)
    else:
        sub = lm[::eff_ds, ::eff_ds, ::eff_ds]
        sub_sp = tuple(float(s) * eff_ds for s in spacing)
        sub_dist = distance_transform_edt(~sub, sampling=sub_sp).astype(np.float32)
    sx, sy, sz = sub_dist.shape
    keep = np.zeros(n_comp + 1, dtype=bool)
    kept_n = 0
    for cid in range(1, n_comp + 1):
        xs, ys, zs = np.nonzero(comp == cid)
        ix = np.minimum(xs // eff_ds, sx - 1)
        iy = np.minimum(ys // eff_ds, sy - 1)
        iz = np.minimum(zs // eff_ds, sz - 1)
        if float(sub_dist[ix, iy, iz].min()) <= float(dilate_mm):
            keep[cid] = True
            kept_n += 1
    out = keep[comp].astype(np.uint8)
    return out, int(n_comp), int(kept_n)


def save_nifti_like(data: np.ndarray, ref_img: nib.Nifti1Image, out_path: Path) -> None:
    out_img = nib.Nifti1Image(data, ref_img.affine, ref_img.header.copy())
    nib.save(out_img, str(out_path))
