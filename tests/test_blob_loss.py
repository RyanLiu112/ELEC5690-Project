"""Unit tests for Lesion-Instance Compound BlobDiceCELoss."""

from __future__ import annotations

import unittest
import torch

from trials_g02.nnunet_ext.blob_loss import BlobDiceCELoss
from trials_g02.nnunet_ext.ood_augment import CTPhysicsOODTransform


class TestBlobLossAndOODAug(unittest.TestCase):
    def test_small_lesion_receives_stronger_gradient_under_blob_loss(self) -> None:
        # Patch with 1 giant lesion (16x16x16 = 4096 vox) + 1 small lesion (3x3x3 = 27 vox)
        target = torch.zeros((1, 1, 36, 36, 36), dtype=torch.long)
        target[:, :, 2:18, 2:18, 2:18] = 1  # giant lesion
        target[:, :, 28:31, 28:31, 28:31] = 1  # small lesion

        small_mask = torch.zeros((36, 36, 36), dtype=torch.bool)
        small_mask[28:31, 28:31, 28:31] = True

        # Model currently segments giant lesion well, but misses small lesion completely
        base_logits = torch.zeros((1, 2, 36, 36, 36), dtype=torch.float32)
        base_logits[:, 0] = 2.0
        base_logits[:, 1] = -2.0
        base_logits[:, 0, 2:18, 2:18, 2:18] = -2.0
        base_logits[:, 1, 2:18, 2:18, 2:18] = 2.0

        # 1) Compare pure Dice vs ROI-Scoped Blob Dice on the missed 27-voxel lesion
        l_g_dice = base_logits.clone().requires_grad_(True)
        BlobDiceCELoss(blob_weight=0.0, weight_ce=0.0, weight_dice=1.0)(l_g_dice, target).backward()
        grad_global_dice = float(l_g_dice.grad[0, 1][small_mask].abs().mean())

        l_b_dice = base_logits.clone().requires_grad_(True)
        BlobDiceCELoss(blob_weight=0.5, weight_ce=0.0, weight_dice=1.0, blob_bce_weight=0.0)(l_b_dice, target).backward()
        grad_blob_dice = float(l_b_dice.grad[0, 1][small_mask].abs().mean())
        self.assertGreater(grad_blob_dice, 20.0 * grad_global_dice)

        # 2) Compare default compound Global(Dice+CE) vs default BlobDiceCELoss (5x+ even on 36^3 patch)
        l_global = base_logits.clone().requires_grad_(True)
        BlobDiceCELoss(blob_weight=0.0)(l_global, target).backward()
        grad_small_global = float(l_global.grad[0, 1][small_mask].abs().mean())

        l_blob = base_logits.clone().requires_grad_(True)
        BlobDiceCELoss(blob_weight=0.5)(l_blob, target).backward()
        grad_small_blob = float(l_blob.grad[0, 1][small_mask].abs().mean())
        self.assertGreater(grad_small_blob, 5.0 * grad_small_global)

    def test_empty_patch_and_ignore_label_safety(self) -> None:
        logits = torch.randn((2, 2, 32, 32, 32), requires_grad=True)
        target = torch.zeros((2, 1, 32, 32, 32), dtype=torch.long)
        target[:, :, 0:2, :, :] = -1  # nnU-Net border pad ignore label

        loss_fn = BlobDiceCELoss(blob_weight=0.5, ignore_label=-1)
        loss = loss_fn(logits, target)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())

    def test_additive_blob_preserves_full_global_background_gradient(self) -> None:
        torch.manual_seed(0)
        logits = torch.randn((2, 2, 32, 32, 32))
        target = torch.zeros((2, 1, 32, 32, 32), dtype=torch.long)
        target[1, 0, 12:16, 12:16, 12:16] = 1  # batch 0 is pure negative CT patch, batch 1 has lesion

        g_only = BlobDiceCELoss(blob_weight=0.0)(logits, target)
        conv = BlobDiceCELoss(blob_weight=0.5, additive_blob=False)(logits, target)
        add = BlobDiceCELoss(blob_weight=0.5, additive_blob=True)(logits, target)
        # convex = 0.5*g + 0.5*b => 0.5*b = conv - 0.5*g => add = g + 0.5*b = conv + 0.5*g
        self.assertTrue(torch.allclose(add, conv + 0.5 * g_only, atol=1e-5))

    def test_topk_ce_amplifies_hard_negative_gradient(self) -> None:
        # Almost all background voxels are easy (confident negative); 10 voxels are hard FPs
        target = torch.zeros((1, 1, 32, 32, 32), dtype=torch.long)
        logits = torch.zeros((1, 2, 32, 32, 32), dtype=torch.float32)
        logits[:, 0] = 6.0
        logits[:, 1] = -6.0
        logits[0, 0, 5:7, 5:7, 5:8] = -3.0  # 12 hard-negative FP voxels
        logits[0, 1, 5:7, 5:7, 5:8] = 3.0

        l_std = logits.clone().requires_grad_(True)
        BlobDiceCELoss(blob_weight=0.0, weight_dice=0.0, topk_ce_percent=100.0)(l_std, target).backward()
        l_topk = logits.clone().requires_grad_(True)
        BlobDiceCELoss(blob_weight=0.0, weight_dice=0.0, topk_ce_percent=10.0)(l_topk, target).backward()

        g_std = float(l_std.grad[0, 1, 5:7, 5:7, 5:8].abs().mean())
        g_topk = float(l_topk.grad[0, 1, 5:7, 5:7, 5:8].abs().mean())
        self.assertGreater(g_topk, 8.0 * g_std)
        # Easy background should receive 0 gradient under TopK-10%
        self.assertEqual(float(l_topk.grad[0, 1, 20:25, 20:25, 20:25].abs().max()), 0.0)

    def test_ood_transform_preserves_optional_sdm_channel(self) -> None:
        # 4 channels: 3 CT windows + 1 Liver SDM channel (index 3)
        img = torch.rand((4, 16, 16, 16), dtype=torch.float32)
        sdm_orig = img[3].clone()
        tr = CTPhysicsOODTransform(
            ct_channels=3,
            p_bolus_shift=1.0,
            p_scanner_noise=1.0,
            p_axial_blur=1.0,
            clip_unit_range=True,
        )
        out = tr(image=img)["image"]
        self.assertEqual(out.shape, img.shape)
        self.assertTrue(torch.allclose(out[3], sdm_orig))
        self.assertGreaterEqual(float(out[:3].min()), 0.0)
        self.assertLessEqual(float(out[:3].max()), 1.0)


if __name__ == "__main__":
    unittest.main()
