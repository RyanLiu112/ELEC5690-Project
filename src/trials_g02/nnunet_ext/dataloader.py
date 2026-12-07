"""Instance-aware nnU-Net v2 DataLoader supporting uniform & volume-weighted lesion sampling.

Compatible with nnunetv2 2.6-2.8+ (`nnUNetDataLoader` + Blosc2) and legacy (`nnUNetDataLoader3D`).
Builds an in-memory 3D 6-connected lesion instance index lazily per training case from the
preprocessed segmentation array (zero extra disk reads when `load_case` is tracked, zero
modification to `nnUNet_preprocessed` files).
"""

from __future__ import annotations

from typing import Any, List, Optional, Tuple

import numpy as np

from .instance_sampler import CaseInstanceIndex

try:
    from nnunetv2.training.dataloading.data_loader import nnUNetDataLoader as _BaseDL
except ImportError:  # Older nnunetv2 (<2.6)
    try:
        from nnunetv2.training.dataloading.data_loader_3d import nnUNetDataLoader3D as _BaseDL
    except ImportError:
        _BaseDL = object  # Allows importing module in lightweight environments without nnunetv2


def _to_numpy_seg(seg: Any) -> np.ndarray:
    """Convert numpy array or blosc2.NDArray segmentation cleanly to a numpy array."""
    if isinstance(seg, np.ndarray):
        return seg
    try:
        return np.asarray(seg[:])
    except Exception:
        return np.asarray(seg)


class _TrackingDatasetProxy:
    """Thin proxy around nnUNetDataset that records the most recently loaded case & seg."""

    def __init__(self, inner: Any, owner: "InstanceAwareNNUNetDataLoader") -> None:
        self._inner = inner
        self._owner = owner

    def load_case(self, identifier: str):
        loaded = self._inner.load_case(identifier)
        self._owner._last_case_id = identifier
        self._owner._last_loaded_seg = loaded[1] if isinstance(loaded, tuple) and len(loaded) >= 2 else None
        return loaded

    def __getitem__(self, key: Any) -> Any:
        return self._inner[key]

    def __len__(self) -> int:
        return len(self._inner)

    def __iter__(self):
        return iter(self._inner)

    def __contains__(self, item: Any) -> bool:
        return item in self._inner

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


class InstanceAwareNNUNetDataLoader(_BaseDL):  # type: ignore[misc, valid-type]
    """Drop-in replacement for nnUNetDataLoader that samples foreground patches by lesion instance."""

    def __init__(
        self,
        *args,
        sampling_mode: str = "inv_sqrt_vol",
        target_spacing_zyx: Tuple[float, float, float] = (1.0, 1.0, 1.0),
        v_median_mm3: float = 1500.0,
        clip_range: Tuple[float, float] = (1.0 / 3.0, 3.0),
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.target_spacing_zyx = tuple(float(x) for x in target_spacing_zyx)
        self.instance_index = CaseInstanceIndex(
            mode=sampling_mode,
            v_median_mm3=v_median_mm3,
            clip_range=clip_range,
        )
        self._inst_rng: Optional[np.random.Generator] = None
        self._last_case_id: Optional[str] = None
        self._last_loaded_seg: Any = None
        self.instance_sampled_count: int = 0
        if hasattr(self, "_data") and hasattr(self._data, "load_case"):
            self._data = _TrackingDatasetProxy(self._data, self)

    def _get_rng(self) -> np.random.Generator:
        if self._inst_rng is None:
            self._inst_rng = np.random.default_rng()
        return self._inst_rng

    def _ensure_case_indexed(self, identifier: str) -> None:
        if self.instance_index.has_case(identifier):
            return
        if self._last_case_id == identifier and self._last_loaded_seg is not None:
            seg_np = _to_numpy_seg(self._last_loaded_seg)
        else:
            loaded = self._data.load_case(identifier)
            seg_np = _to_numpy_seg(loaded[1])
        self.instance_index.register_case(identifier, seg_np, spacing_zyx=self.target_spacing_zyx)

    def _compute_bounds(self, data_shape: np.ndarray) -> Tuple[List[int], List[int]]:
        need_to_pad = self.need_to_pad.copy()
        dim = len(data_shape)
        for d in range(dim):
            if need_to_pad[d] + data_shape[d] < self.patch_size[d]:
                need_to_pad[d] = self.patch_size[d] - data_shape[d]
        lbs = [-need_to_pad[i] // 2 for i in range(dim)]
        ubs = [data_shape[i] + need_to_pad[i] // 2 + need_to_pad[i] % 2 - self.patch_size[i] for i in range(dim)]
        return lbs, ubs

    def _sample_instance_bbox(
        self, identifier: str, data_shape: np.ndarray
    ) -> Optional[Tuple[List[int], List[int]]]:
        self._ensure_case_indexed(identifier)
        coord = self.instance_index.sample_voxel(identifier, rng=self._get_rng())
        if coord is None:
            return None
        lbs, ubs = self._compute_bounds(data_shape)
        dim = len(data_shape)
        bbox_lbs = [
            max(lbs[d], min(ubs[d], int(coord[d]) - int(self.patch_size[d]) // 2))
            for d in range(dim)
        ]
        bbox_ubs = [bbox_lbs[d] + int(self.patch_size[d]) for d in range(dim)]
        self.instance_sampled_count += 1
        return bbox_lbs, bbox_ubs

    def get_bbox(
        self,
        *args,
        **kwargs,
    ):
        """Override foreground sampling to select a lesion instance before picking a center voxel.

        Supports BOTH nnU-Net v2 signatures:
        1) `get_bbox(identifier: str, data_shape, force_fg, ...)`
        2) `get_bbox(data_shape, force_fg, class_locations, ...)` (uses `_TrackingDatasetProxy` id)
        """
        identifier: Optional[str] = None
        data_shape = None
        force_fg = False

        if len(args) >= 3 and isinstance(args[0], str):
            identifier, data_shape, force_fg = args[0], args[1], bool(args[2])
        elif len(args) >= 2 and not isinstance(args[0], str):
            identifier = self._last_case_id
            data_shape = args[0]
            force_fg = bool(args[1])
        elif "data_shape" in kwargs and "force_fg" in kwargs:
            identifier = kwargs.get("identifier", self._last_case_id)
            data_shape = kwargs["data_shape"]
            force_fg = bool(kwargs["force_fg"])

        if force_fg and identifier is not None and data_shape is not None:
            bbox = self._sample_instance_bbox(identifier, np.asarray(data_shape))
            if bbox is not None:
                return bbox
        return super().get_bbox(*args, **kwargs)
