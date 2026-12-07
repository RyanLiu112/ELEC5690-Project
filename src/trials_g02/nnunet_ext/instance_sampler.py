"""Lesion-instance foreground patch sampler for scale-balanced 3D training.

Replaces nnU-Net's default voxel-uniform foreground sampling (which is dominated
by giant >100,000 mm^3 lesions) with lesion-instance sampling in two ablation modes:
- `uniform`: equal probability per 3D 6-connected lesion instance within a case.
- `inv_sqrt_vol`: w_i = clip(sqrt(V_median / V_i), 1/3, 3), normalized per case.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.ndimage import find_objects, label as cc_label


@dataclass(frozen=True)
class LesionInstance:
    instance_id: int
    voxels: int
    volume_mm3: float
    coords_zyx: np.ndarray  # shape (M, 3), int32 coordinates within the preprocessed volume


def extract_lesion_instances(
    seg_zyx: np.ndarray,
    spacing_zyx: Tuple[float, float, float] = (1.0, 1.0, 1.0),
    fg_label: int = 1,
    min_volume_mm3: float = 10.0,
    max_coords_per_instance: int = 2000,
    rng: Optional[np.random.Generator] = None,
) -> List[LesionInstance]:
    """Extract 3D 6-connected lesion instances and cached candidate voxel coordinates.

    Filters out <10 mm^3 1-5 voxel annotation dust fragments (discovered in TriALS-209/212
    during real-data audit) so dust specks do not receive maximum inverse-volume weight;
    falls back to keeping all components if none exceed min_volume_mm3.
    """
    if seg_zyx.ndim == 4:
        seg_zyx = seg_zyx[0]
    fg = seg_zyx == fg_label
    z_any = np.any(fg, axis=(1, 2))
    if not np.any(z_any):
        return []
    z0, z1 = int(np.argmax(z_any)), int(len(z_any) - np.argmax(z_any[::-1]))
    fg_z = fg[z0:z1]
    y_any = np.any(fg_z, axis=(0, 2))
    y0, y1 = int(np.argmax(y_any)), int(len(y_any) - np.argmax(y_any[::-1]))
    fg_zy = fg_z[:, y0:y1]
    x_any = np.any(fg_zy, axis=(0, 1))
    x0, x1 = int(np.argmax(x_any)), int(len(x_any) - np.argmax(x_any[::-1]))
    fg_crop = fg_zy[:, :, x0:x1]
    crop_offset = np.array([z0, y0, x0], dtype=np.int32)

    comp, n_comp = cc_label(fg_crop)
    if n_comp == 0:
        return []

    vox_vol = float(spacing_zyx[0] * spacing_zyx[1] * spacing_zyx[2])
    slices = find_objects(comp)
    rng = rng or np.random.default_rng(0)
    all_instances: List[LesionInstance] = []

    for cid, slc in enumerate(slices, start=1):
        if slc is None:
            continue
        local_coords = np.argwhere(comp[slc] == cid)
        n_vox = int(len(local_coords))
        if n_vox == 0:
            continue
        offset = crop_offset + np.array([slc[0].start, slc[1].start, slc[2].start], dtype=np.int32)
        coords = local_coords.astype(np.int32) + offset
        if n_vox > max_coords_per_instance:
            idx = rng.choice(n_vox, size=max_coords_per_instance, replace=False)
            coords = coords[idx]
        all_instances.append(
            LesionInstance(
                instance_id=cid,
                voxels=n_vox,
                volume_mm3=n_vox * vox_vol,
                coords_zyx=coords,
            )
        )
    filtered = [inst for inst in all_instances if inst.volume_mm3 >= min_volume_mm3]
    return filtered if filtered else all_instances


def compute_instance_probs(
    volumes_mm3: Sequence[float],
    mode: str = "inv_sqrt_vol",
    v_median_mm3: Optional[float] = None,
    clip_range: Tuple[float, float] = (1.0 / 3.0, 3.0),
) -> np.ndarray:
    """Compute normalized per-instance sampling probabilities."""
    vols = np.asarray(volumes_mm3, dtype=np.float64)
    if vols.size == 0:
        return np.array([], dtype=np.float64)
    if mode == "uniform":
        return np.full(vols.size, 1.0 / vols.size, dtype=np.float64)
    if mode == "inv_sqrt_vol":
        v_med = float(v_median_mm3) if v_median_mm3 is not None else float(np.median(vols))
        v_med = max(v_med, 1e-3)
        raw_w = np.sqrt(v_med / np.maximum(vols, 1e-3))
        clipped = np.clip(raw_w, clip_range[0], clip_range[1])
        return clipped / clipped.sum()
    raise ValueError(f"Unsupported sampling mode '{mode}'. Use 'uniform' or 'inv_sqrt_vol'.")


class CaseInstanceIndex:
    """In-memory cache of lesion instances and probabilities for a training fold."""

    def __init__(
        self,
        mode: str = "inv_sqrt_vol",
        v_median_mm3: float = 1500.0,
        clip_range: Tuple[float, float] = (1.0 / 3.0, 3.0),
    ) -> None:
        self.mode = mode
        self.v_median_mm3 = v_median_mm3
        self.clip_range = clip_range
        self._cache: Dict[str, Tuple[List[LesionInstance], np.ndarray]] = {}
        self.bucket_hits: Dict[str, int] = {"<100": 0, "100-1k": 0, "1k-10k": 0, ">=10k": 0}

    def register_case(
        self,
        case_id: str,
        seg_zyx: np.ndarray,
        spacing_zyx: Tuple[float, float, float],
    ) -> int:
        instances = extract_lesion_instances(seg_zyx, spacing_zyx=spacing_zyx)
        probs = compute_instance_probs(
            [inst.volume_mm3 for inst in instances],
            mode=self.mode,
            v_median_mm3=self.v_median_mm3,
            clip_range=self.clip_range,
        )
        self._cache[case_id] = (instances, probs)
        return len(instances)

    def has_case(self, case_id: str) -> bool:
        return case_id in self._cache

    def sample_voxel(
        self,
        case_id: str,
        rng: Optional[np.random.Generator] = None,
    ) -> Optional[np.ndarray]:
        if case_id not in self._cache:
            return None
        instances, probs = self._cache[case_id]
        if not instances:
            return None
        rng = rng or np.random.default_rng()
        idx = int(rng.choice(len(instances), p=probs))
        inst = instances[idx]
        vox_idx = int(rng.integers(0, len(inst.coords_zyx)))

        v = inst.volume_mm3
        if v < 100.0:
            self.bucket_hits["<100"] += 1
        elif v < 1000.0:
            self.bucket_hits["100-1k"] += 1
        elif v < 10000.0:
            self.bucket_hits["1k-10k"] += 1
        else:
            self.bucket_hits[">=10k"] += 1

        return inst.coords_zyx[vox_idx]
