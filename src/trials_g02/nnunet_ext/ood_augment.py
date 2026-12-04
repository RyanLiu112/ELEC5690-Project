"""Physics-inspired cross-center CT OOD augmentations for venous-phase liver imaging.

Targets the exact scanner/protocol shifts measured across Egypt, China, and External
(Nanfang) cohorts in TriALS:
1. Contrast-bolus & vendor attenuation shift: synchronized additive/multiplicative
   intensity shift on CT channels only (never touches optional anatomical SDM channel).
2. Scanner noise-floor variation: Siemens vs GE/United Imaging noise floor differences.
3. Axial partial-volume blur (Z-axis only): simulates 0.63-1.56 mm slice thickness shift.
"""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn.functional as F


class CTPhysicsOODTransform:
    """Callable batchgeneratorsv2-compatible dict transform (`data_dict -> data_dict`).

    Operates on tensor `data_dict["image"]` of shape (C, D, H, W) in [0, 1] (or z-scored),
    modifying only CT channels `0..ct_channels-1` so any appended Liver SDM channel stays intact.
    """

    def __init__(
        self,
        ct_channels: int = 3,
        p_bolus_shift: float = 0.35,
        bolus_scale_range: Tuple[float, float] = (0.85, 1.15),
        bolus_offset_range: Tuple[float, float] = (-0.08, 0.08),
        p_scanner_noise: float = 0.25,
        noise_std_range: Tuple[float, float] = (0.01, 0.05),
        p_axial_blur: float = 0.25,
        axial_sigma_range: Tuple[float, float] = (0.4, 1.2),
        clip_unit_range: bool = True,
    ) -> None:
        self.ct_channels = ct_channels
        self.p_bolus_shift = p_bolus_shift
        self.bolus_scale_range = bolus_scale_range
        self.bolus_offset_range = bolus_offset_range
        self.p_scanner_noise = p_scanner_noise
        self.noise_std_range = noise_std_range
        self.p_axial_blur = p_axial_blur
        self.axial_sigma_range = axial_sigma_range
        self.clip_unit_range = clip_unit_range

    @staticmethod
    def _blur_z_axis(vol: torch.Tensor, sigma: float) -> torch.Tensor:
        """Apply 1D Gaussian blur strictly along axis D of shape (C, D, H, W)."""
        radius = max(1, int(round(2.5 * sigma)))
        coords = torch.arange(-radius, radius + 1, dtype=vol.dtype, device=vol.device)
        kernel = torch.exp(-0.5 * (coords / sigma) ** 2)
        kernel = kernel / kernel.sum()
        # Conv3d with kernel (1, 1, K, 1, 1) per channel
        c = vol.shape[0]
        weight = kernel.view(1, 1, -1, 1, 1).expand(c, 1, -1, 1, 1)
        x = vol.unsqueeze(0)  # (1, C, D, H, W)
        x_pad = F.pad(x, (0, 0, 0, 0, radius, radius), mode="replicate")
        return F.conv3d(x_pad, weight, groups=c).squeeze(0)

    def apply_tensor(self, img: torch.Tensor) -> torch.Tensor:
        """Apply physics-based OOD perturbations to a (C, D, H, W) float tensor."""
        n_ct = min(self.ct_channels, img.shape[0])
        ct = img[:n_ct].clone()

        # 1. Synchronized contrast bolus / kVp attenuation shift
        if torch.rand(1).item() < self.p_bolus_shift:
            lo_s, hi_s = self.bolus_scale_range
            lo_b, hi_b = self.bolus_offset_range
            scale = lo_s + (hi_s - lo_s) * torch.rand(1).item()
            offset = lo_b + (hi_b - lo_b) * torch.rand(1).item()
            ct = ct * scale + offset

        # 2. Scanner noise floor simulation (correlated across window channels)
        if torch.rand(1).item() < self.p_scanner_noise:
            lo_n, hi_n = self.noise_std_range
            std = lo_n + (hi_n - lo_n) * torch.rand(1).item()
            base_noise = torch.randn((1, *ct.shape[1:]), dtype=ct.dtype, device=ct.device) * std
            ct = ct + base_noise

        # 3. Axial partial-volume smoothing along Z (axis 0 of D, H, W)
        if torch.rand(1).item() < self.p_axial_blur and ct.shape[1] >= 8:
            lo_g, hi_g = self.axial_sigma_range
            sigma = lo_g + (hi_g - lo_g) * torch.rand(1).item()
            ct = self._blur_z_axis(ct, sigma)

        if self.clip_unit_range:
            ct = ct.clamp(0.0, 1.0)

        out = img.clone()
        out[:n_ct] = ct
        return out

    def __call__(self, **data_dict):
        # batchgeneratorsv2 (nnunetv2 >= 2.5): tensor under "image" of shape (C, D, H, W)
        if "image" in data_dict and isinstance(data_dict["image"], torch.Tensor):
            data_dict["image"] = self.apply_tensor(data_dict["image"])
        # Legacy batchgenerators v1: numpy array under "data" of shape (B, C, D, H, W)
        elif "data" in data_dict:
            arr = data_dict["data"]
            t = torch.as_tensor(arr, dtype=torch.float32)
            if t.ndim == 5:
                out = torch.stack([self.apply_tensor(t[b]) for b in range(t.shape[0])], dim=0)
            else:
                out = self.apply_tensor(t)
            data_dict["data"] = out.numpy() if not isinstance(arr, torch.Tensor) else out
        return data_dict
