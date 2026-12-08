"""Metric-aligned 3D Hysteresis (Seed-and-Grow) & physical-prior post-processing.

Directly addresses the official TriALS 6-metric ranking protocol:
- 4/6 metrics are connected-component lesion detection metrics (`precision`, `recall`,
  `precision_greater_zero`, `recall_greater_zero`) computed on 6-connected components.
- Single thresholding couples FP rejection with boundary shrinkage (shrinking a lesion
  can drop overlap <= 0.5, turning a TP into BOTH a FP and a FN!).
- 3D Hysteresis decouples detection confidence (tau_seed) from boundary delineation
  (tau_grow): only connected components above tau_grow that contain at least one high-
  confidence core voxel >= tau_seed are retained.
- Optional physical-prior filter removes physically implausible single-slice / micro-
  speckle noise consistent with TriALS radiologist inclusion criteria (>= 2 slices, >= 3 mm).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
from scipy.ndimage import binary_closing, binary_fill_holes, find_objects, label as cc_label


@dataclass(frozen=True)
class HysteresisConfig:
    tau_seed: float = 0.65
    tau_grow: float = 0.40
    min_z_span: int = 2
    min_volume_mm3: float = 12.0  # Smallest genuine lesion in real TriALS audit is 14.44 mm^3
    fill_holes: bool = True
    # Keep high-confidence micro-lesions even if below min_volume_mm3 (set >1.0, e.g. 1.01, to disable bypass)
    high_conf_rescue: float = 0.85
    # Safety floor for high-confidence rescue so 1-voxel/single-slice noise spikes are never rescued
    rescue_min_vol_mm3: float = 0.0
    rescue_min_z_span: int = 1
    # Minimum count of seed voxels (>= tau_seed) required inside a component to reject 1-voxel spikes
    min_seed_voxels: int = 1
    # Minimum mean probability inside the grown component (0.0 disables)
    min_mean_prob: float = 0.0
    # Optional 3D 6-connected binary closing iterations before CC labeling to bridge 1-voxel tumor cracks
    close_iters: int = 0
    # Dominant-mass relative noise floor: when a scan's largest seed-passing component >= 50,000 mm^3,
    # drop tiny perilesional satellites smaller than `min_rel_vol_ratio * max_vol_mm3` (0.0 disables)
    min_rel_vol_ratio: float = 0.0


def _tight_bbox_3d(mask: np.ndarray) -> Tuple[slice, slice, slice]:
    xs = np.flatnonzero(mask.any(axis=(1, 2)))
    ys = np.flatnonzero(mask.any(axis=(0, 2)))
    zs = np.flatnonzero(mask.any(axis=(0, 1)))
    return (
        slice(int(xs[0]), int(xs[-1]) + 1),
        slice(int(ys[0]), int(ys[-1]) + 1),
        slice(int(zs[0]), int(zs[-1]) + 1),
    )


def hysteresis_postprocess(
    prob_map: np.ndarray,
    spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0),
    config: HysteresisConfig = HysteresisConfig(),
    z_axis: int = 2,
    liver_mask: Optional[np.ndarray] = None,
    liver_dilate_mm: float = 8.0,
) -> np.ndarray:
    """Convert a 3D foreground probability volume [0, 1] into a binary {0, 1} uint8 mask.

    Args:
        prob_map: 3D float array of lesion probabilities in [0, 1].
        spacing: Voxel spacing matching `prob_map` axis order (mm).
        config: Hysteresis & physical-prior thresholds.
        z_axis: Axial slice axis index (2 for NIfTI X,Y,Z; 0 for SimpleITK/nnU-Net Z,Y,X).
        liver_mask: Optional Track B binary liver mask in the same grid.
        liver_dilate_mm: Margin outside liver contour to preserve subcapsular lesions.
    """
    if prob_map.ndim != 3:
        raise ValueError(f"Expected 3D probability map, got shape {prob_map.shape}")
    if config.tau_grow > config.tau_seed:
        raise ValueError(f"tau_grow ({config.tau_grow}) must be <= tau_seed ({config.tau_seed})")

    grow_mask = prob_map >= config.tau_grow
    if not np.any(grow_mask):
        return np.zeros(prob_map.shape, dtype=np.uint8)

    if liver_mask is not None and np.any(liver_mask > 0):
        from trials_g02.data.liver_roi import gate_predictions_by_liver

        grow_mask = gate_predictions_by_liver(
            grow_mask.astype(np.uint8), liver_mask, spacing=spacing, dilate_mm=liver_dilate_mm
        ).astype(bool)
        if not np.any(grow_mask):
            return np.zeros(prob_map.shape, dtype=np.uint8)

    # Crop to tight candidate bbox before 3D connected components (~50x faster on 512x512x600 CT)
    bbox = _tight_bbox_3d(grow_mask)
    if config.close_iters > 0:
        pad = int(config.close_iters)
        bbox = tuple(
            slice(max(0, s.start - pad), min(grow_mask.shape[d], s.stop + pad))
            for d, s in enumerate(bbox)
        )
    grow_sub = grow_mask[bbox]
    prob_sub = prob_map[bbox]

    if config.close_iters > 0:
        grow_sub = binary_closing(grow_sub, iterations=int(config.close_iters))
        if not np.any(grow_sub):
            return np.zeros(prob_map.shape, dtype=np.uint8)

    # 6-connectivity matches scipy.ndimage.label default in official evaluate.py
    comp, n_comp = cc_label(grow_sub)
    if n_comp == 0:
        return np.zeros(prob_map.shape, dtype=np.uint8)

    vox_vol = float(spacing[0] * spacing[1] * spacing[2])
    slices = find_objects(comp)
    out_sub = np.zeros(grow_sub.shape, dtype=np.uint8)

    candidates = []
    for cid, slc in enumerate(slices, start=1):
        if slc is None:
            continue
        sub_mask = comp[slc] == cid
        sub_probs = prob_sub[slc][sub_mask]
        peak_prob = float(sub_probs.max())

        # 1. Hysteresis seed test: component must contain >= min_seed_voxels high-confidence core voxels
        if peak_prob < config.tau_seed:
            continue
        if config.min_seed_voxels > 1:
            if int(np.count_nonzero(sub_probs >= config.tau_seed)) < config.min_seed_voxels:
                continue

        # 2. Optional mean probability gate (rejects noisy single-spike diffuse haze)
        if config.min_mean_prob > 0.0 and float(sub_probs.mean()) < config.min_mean_prob:
            continue

        vol_mm3 = int(np.count_nonzero(sub_mask)) * vox_vol
        z_span = int(slc[z_axis].stop - slc[z_axis].start)
        candidates.append((slc, sub_mask, peak_prob, vol_mm3, z_span))

    if not candidates:
        return np.zeros(prob_map.shape, dtype=np.uint8)

    max_seed_vol = max(c[3] for c in candidates)
    rel_floor_mm3 = (
        config.min_rel_vol_ratio * max_seed_vol
        if (config.min_rel_vol_ratio > 0.0 and max_seed_vol >= 50000.0)
        else 0.0
    )

    for slc, sub_mask, peak_prob, vol_mm3, z_span in candidates:
        if rel_floor_mm3 > 0.0 and vol_mm3 < rel_floor_mm3:
            continue

        # 3. Physical-prior filter (with optional multi-slice high-confidence micro-lesion rescue)
        can_rescue = (
            peak_prob >= config.high_conf_rescue
            and vol_mm3 >= config.rescue_min_vol_mm3
            and z_span >= config.rescue_min_z_span
        )
        if not can_rescue:
            if z_span < config.min_z_span:
                continue
            if vol_mm3 < config.min_volume_mm3:
                continue

        if config.fill_holes and sub_mask.size > 8:
            sub_mask = binary_fill_holes(sub_mask)

        out_sub[slc][sub_mask] = 1

    out = np.zeros(prob_map.shape, dtype=np.uint8)
    out[bbox] = out_sub
    return out
