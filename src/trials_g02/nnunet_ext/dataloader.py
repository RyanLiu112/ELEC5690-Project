"""Instance-aware nnU-Net v2 DataLoader supporting uniform & volume-weighted lesion sampling.

Compatible with both newer `nnunetv2` (`nnUNetDataLoader`) and older versions (`nnUNetDataLoader3D`).
Builds an in-memory 3D 6-connected lesion instance index lazily per training case from the
preprocessed segmentation array so zero modification to `nnUNet_preprocessed` files is needed.
"""

from __future__ import annotations

from typing import Optional, Tuple, Union, List

import numpy as np

from .instance_sampler import CaseInstanceIndex

try:
    from nnunetv2.training.dataloading.data_loader import nnUNetDataLoader as _BaseDL
except ImportError:  # Older nnunetv2 (<2.6)
    try:
        from nnunetv2.training.dataloading.data_loader_3d import nnUNetDataLoader3D as _BaseDL
    except ImportError:
        _BaseDL = object  # Allows importing module in lightweight environments without nnunetv2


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

    def _get_rng(self) -> np.random.Generator:
        if self._inst_rng is None:
            self._inst_rng = np.random.default_rng()
        return self._inst_rng

    def _ensure_case_indexed(self, identifier: str) -> None:
        if self.instance_index.has_case(identifier):
            return
        loaded = self._data.load_case(identifier)
        # nnunetv2 >= 2.6 returns (data, seg, seg_prev); older returns (data, seg, properties)
        seg = loaded[1]
        seg_np = np.asarray(seg)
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

    def get_bbox(
        self,
        *args,
        **kwargs,
    ):
        """Override foreground sampling to select a lesion instance before picking a center voxel.

        Supports both nnunetv2 >= 2.6 signature:
            get_bbox(identifier, data_shape, force_fg, overwrite_class=None, verbose=False)
        and older nnunetv2 (<2.6) signature:
            get_bbox(data_shape, force_fg, class_locations, overwrite_class=None, verbose=False)
        """
        # Detect newer signature where first positional arg is string case identifier
        if len(args) >= 3 and isinstance(args[0], str):
            identifier, data_shape, force_fg = args[0], args[1], args[2]
            if force_fg:
                self._ensure_case_indexed(identifier)
                coord = self.instance_index.sample_voxel(identifier, rng=self._get_rng())
                if coord is not None:
                    lbs, ubs = self._compute_bounds(data_shape)
                    dim = len(data_shape)
                    bbox_lbs = [
                        max(lbs[d], min(ubs[d], int(coord[d]) - int(self.patch_size[d]) // 2))
                        for d in range(dim)
                    ]
                    bbox_ubs = [bbox_lbs[d] + int(self.patch_size[d]) for d in range(dim)]
                    return bbox_lbs, bbox_ubs
        return super().get_bbox(*args, **kwargs)
