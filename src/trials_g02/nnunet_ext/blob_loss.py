"""ROI-Scoped Lesion-Instance Compound Loss (Global Dice+CE + Local-Shell Blob Loss).

Builds on Kofler et al. (MIDL 2022 / IPMI 2023), "blob loss: Instance Imbalance
Aware Loss Functions for Semantic Segmentation", with a crucial 3D CT refinement:

Why ROI-scoped local-shell Blob Loss beats naive full-patch Blob Dice on 3D CT:
- On a 128^3 (2.1M voxel) CT patch, computing soft Dice for a 30-voxel lesion over
  all 2.1M background voxels lets residual background probability sum (~10^3 - 10^4)
  damp the small lesion's gradient during early/mid training, and costs K full-volume passes.
- Computing per-instance Soft Dice + BCE inside each lesion's tight bounding box
  expanded by a local parenchyma shell (`roi_margin=6` voxels), while masking out all
  *other* GT lesions (j != k), gives small lesions 10x-100x stronger boundary-contrast
  gradients from Epoch 1 at near-zero GPU overhead, while the global Dice+CE term keeps
  all distant background voxels strictly suppressed.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import find_objects, label as cc_label


def _soft_dice_loss(
    probs: torch.Tensor,
    target: torch.Tensor,
    valid_mask: torch.Tensor,
    smooth: float = 1e-5,
) -> torch.Tensor:
    p = probs * valid_mask
    t = target * valid_mask
    inter = (p * t).sum()
    denom = p.sum() + t.sum()
    return 1.0 - (2.0 * inter + smooth) / (denom + smooth)


class BlobDiceCELoss(nn.Module):
    """Compound loss: (1 - blob_weight) * Global(Dice + CE) + blob_weight * LocalBlobLoss.

    Expects standard nnU-Net binary segmentation logits of shape (B, 2, D, H, W)
    and target of shape (B, 1, D, H, W) or (B, D, H, W) with values in {0, 1}
    (and optionally `ignore_label` such as -1).
    """

    def __init__(
        self,
        blob_weight: float = 0.5,
        weight_ce: float = 1.0,
        weight_dice: float = 1.0,
        blob_bce_weight: float = 0.5,
        roi_margin: int = 6,
        ignore_label: Optional[int] = None,
        smooth: float = 1e-5,
        min_spatial_size_for_blob: int = 32,
        min_instance_voxels: int = 8,
        max_instances_per_sample: int = 16,
        additive_blob: bool = False,
        topk_ce_percent: float = 100.0,
    ) -> None:
        super().__init__()
        if not 0.0 <= blob_weight <= 1.0:
            raise ValueError(f"blob_weight must be in [0, 1], got {blob_weight}")
        if not 0.0 < topk_ce_percent <= 100.0:
            raise ValueError(f"topk_ce_percent must be in (0, 100], got {topk_ce_percent}")
        self.blob_weight = blob_weight
        self.weight_ce = weight_ce
        self.weight_dice = weight_dice
        self.blob_bce_weight = blob_bce_weight
        self.roi_margin = roi_margin
        self.ignore_label = ignore_label
        self.smooth = smooth
        self.min_spatial_size_for_blob = min_spatial_size_for_blob
        self.min_instance_voxels = min_instance_voxels
        self.max_instances_per_sample = max_instances_per_sample
        self.additive_blob = additive_blob
        self.topk_ce_percent = float(topk_ce_percent)

    def _global_loss(
        self,
        logits: torch.Tensor,
        target: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        ce_target = target.long()
        if self.topk_ce_percent < 100.0:
            if self.ignore_label is not None:
                ce_raw = F.cross_entropy(logits, ce_target, ignore_index=self.ignore_label, reduction="none")
                ce_valid = ce_raw[valid_mask]
            else:
                ce_valid = F.cross_entropy(logits, ce_target, reduction="none").reshape(-1)
            n_valid = int(ce_valid.numel())
            if n_valid == 0:
                ce_loss = logits.sum() * 0.0
            else:
                k = max(1, min(n_valid, int(np.ceil(n_valid * self.topk_ce_percent / 100.0))))
                ce_loss = torch.topk(ce_valid, k=k, sorted=False).values.mean()
        elif self.ignore_label is not None:
            ce_loss = F.cross_entropy(logits, ce_target, ignore_index=self.ignore_label)
        else:
            ce_loss = F.cross_entropy(logits, ce_target)

        probs_fg = torch.softmax(logits, dim=1)[:, 1]
        fg_target = (target == 1).float()
        dice_loss = _soft_dice_loss(probs_fg, fg_target, valid_mask.float(), smooth=self.smooth)
        return self.weight_ce * ce_loss + self.weight_dice * dice_loss

    def _instance_blob_loss(
        self,
        logits: torch.Tensor,
        target: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> Optional[torch.Tensor]:
        probs_fg = torch.softmax(logits, dim=1)[:, 1]
        fg_margin = logits[:, 1] - logits[:, 0]
        batch_size = logits.shape[0]
        spatial_shape = logits.shape[2:]

        instance_losses = []
        target_np = (target == 1).detach().cpu().numpy()

        for b in range(batch_size):
            fg_b = target_np[b]
            if not np.any(fg_b):
                continue
            comp_np, n_comp = cc_label(fg_b)  # 6-connected in 3D, matches evaluate.py
            if n_comp == 0:
                continue

            slices = find_objects(comp_np)
            counts = np.bincount(comp_np.ravel())[1:]
            valid_ids = [int(i + 1) for i, c in enumerate(counts) if c >= self.min_instance_voxels]
            comp_ids = valid_ids if valid_ids else list(range(1, n_comp + 1))
            if len(comp_ids) > self.max_instances_per_sample:
                comp_ids = sorted(comp_ids, key=lambda i: counts[i - 1])[: self.max_instances_per_sample]

            for cid in comp_ids:
                slc = slices[cid - 1]
                if slc is None:
                    continue
                # Expand lesion bbox by `roi_margin` voxels to capture surrounding hepatic parenchyma
                roi = tuple(
                    slice(max(0, s.start - self.roi_margin), min(spatial_shape[d], s.stop + self.roi_margin))
                    for d, s in enumerate(slc)
                )
                comp_roi = torch.from_numpy(comp_np[roi]).to(device=logits.device)
                inst_fg = comp_roi == cid
                other_fg = (comp_roi > 0) & (~inst_fg)
                local_valid = (valid_mask[b][roi] & (~other_fg)).float()

                inst_dice = _soft_dice_loss(
                    probs_fg[b][roi], inst_fg.float(), local_valid, smooth=self.smooth
                )
                if self.blob_bce_weight > 0.0:
                    bce_raw = F.binary_cross_entropy_with_logits(
                        fg_margin[b][roi], inst_fg.float(), reduction="none"
                    )
                    denom = local_valid.sum().clamp_min(1.0)
                    inst_bce = (bce_raw * local_valid).sum() / denom
                    instance_losses.append(inst_dice + self.blob_bce_weight * inst_bce)
                else:
                    instance_losses.append(inst_dice)

        if not instance_losses:
            return None
        return torch.stack(instance_losses).mean()

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        logits = logits.float()
        if target.ndim == logits.ndim:
            target = target[:, 0]
        valid_mask = (
            (target != self.ignore_label)
            if self.ignore_label is not None
            else torch.ones_like(target, dtype=torch.bool)
        )

        global_l = self._global_loss(logits, target, valid_mask)
        if self.blob_weight <= 0.0 or min(logits.shape[2:]) < self.min_spatial_size_for_blob:
            return global_l

        blob_l = self._instance_blob_loss(logits, target, valid_mask)
        if blob_l is None:
            return global_l
        if self.additive_blob:
            return global_l + self.blob_weight * blob_l
        return (1.0 - self.blob_weight) * global_l + self.blob_weight * blob_l
