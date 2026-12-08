"""Clean, modular nnU-Net v2 custom Trainer family for TriALS Task 1 ablations.

All trainers inherit from `_TriALSBaseTrainer` so every ablation differs by ONLY
the single target factor (equal seed, epochs, network, patch size, and LR budget):

- `nnUNetTrainer_TriALS_250ep` / `_500ep`      : Controlled baseline (default sampler + Dice+CE)
- `nnUNetTrainer_TriALS_OODAug_250ep`          : + Physics-inspired CT OOD augmentation
- `nnUNetTrainer_TriALS_InstUniform_250ep`     : + OOD aug + uniform lesion-instance sampling
- `nnUNetTrainer_TriALS_InstVol_250ep`         : + OOD aug + volume-weighted instance sampling
- `nnUNetTrainer_TriALS_InstVolBlob_250ep`     : + OOD aug + volume-weighted sampling + Blob Loss
- `nnUNetTrainer_TriALS_InstVolBlob_500ep`     : Full 500-epoch proposed model (Track A final)
- `nnUNetTrainer_TriALS_InstVolBlob_FT250ep`   : Fine-tuning LR schedule (1e-3) for Track B pretraining
"""

from __future__ import annotations

import numpy as np
import torch

from trials_g02.nnunet_ext.blob_loss import BlobDiceCELoss
from trials_g02.nnunet_ext.dataloader import InstanceAwareNNUNetDataLoader
from trials_g02.nnunet_ext.ood_augment import CTPhysicsOODTransform

try:
    from nnunetv2.training.loss.deep_supervision import DeepSupervisionWrapper
    from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
except ImportError:  # Allows importing/inspecting module on machines without nnunetv2 installed
    DeepSupervisionWrapper = None
    nnUNetTrainer = object  # type: ignore[misc, assignment]


class _TriALSBaseTrainer(nnUNetTrainer):  # type: ignore[misc, valid-type]
    """Configurable base trainer exposing clean switches for each proposed component."""

    # Subclass switches (keep equal across controlled ablations!)
    TRIALS_NUM_EPOCHS: int = 250
    TRIALS_INITIAL_LR: float = 1e-2
    TRIALS_USE_OOD_AUG: bool = False
    TRIALS_SAMPLING_MODE: str | None = None  # None (default voxel), "uniform", or "inv_sqrt_vol"
    TRIALS_BLOB_WEIGHT: float = 0.0  # 0.0 -> default nnU-Net DC+CE; >0 -> BlobDiceCELoss
    TRIALS_BLOB_ADDITIVE: bool = False  # If True: global_l + blob_weight * blob_l (full background suppression)
    TRIALS_TOPK_CE_PERCENT: float = 100.0  # <100 enables online hard-negative TopK CE mining (e.g. 10.0)
    TRIALS_V_MEDIAN_MM3: float = 1532.0  # Empirical median lesion volume (1532.17 mm^3) from 80-case TriALS audit
    TRIALS_CT_CHANNELS: int = 3  # Only augment CT channels (protects optional Ch3 Liver SDM)
    TRIALS_OVERSAMPLE_FG: float | None = None  # Optional override for oversample_foreground_percent

    def __init__(
        self,
        plans: dict,
        configuration: str,
        fold: int,
        dataset_json: dict,
        device: torch.device = torch.device("cuda"),
    ):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_epochs = self.TRIALS_NUM_EPOCHS
        self.initial_lr = self.TRIALS_INITIAL_LR
        if self.TRIALS_OVERSAMPLE_FG is not None:
            self.oversample_foreground_percent = float(self.TRIALS_OVERSAMPLE_FG)

    def _build_loss(self):
        if self.TRIALS_BLOB_WEIGHT <= 0.0 and self.TRIALS_TOPK_CE_PERCENT >= 100.0:
            return super()._build_loss()

        base_loss = BlobDiceCELoss(
            blob_weight=self.TRIALS_BLOB_WEIGHT,
            weight_ce=1.0,
            weight_dice=1.0,
            blob_bce_weight=0.5,
            roi_margin=6,
            ignore_label=self.label_manager.ignore_label,
            additive_blob=self.TRIALS_BLOB_ADDITIVE,
            topk_ce_percent=self.TRIALS_TOPK_CE_PERCENT,
        )
        if self.enable_deep_supervision and DeepSupervisionWrapper is not None:
            ds_scales = self._get_deep_supervision_scales()
            weights = np.array([1.0 / (2 ** i) for i in range(len(ds_scales))], dtype=np.float64)
            if len(weights) > 1:
                weights[-1] = 0.0
            weights = weights / weights.sum()
            return DeepSupervisionWrapper(base_loss, weights)
        return base_loss

    @classmethod
    def get_training_transforms(cls, *args, **kwargs):
        tr = super().get_training_transforms(*args, **kwargs)
        if not cls.TRIALS_USE_OOD_AUG:
            return tr
        # Insert our physics OOD transform before DeepSupervision downsampling (near end of image augs)
        ood = CTPhysicsOODTransform(ct_channels=cls.TRIALS_CT_CHANNELS, clip_unit_range=True)
        if hasattr(tr, "transforms") and isinstance(tr.transforms, list):
            insert_idx = max(0, len(tr.transforms) - 2)
            tr.transforms.insert(insert_idx, ood)
        return tr

    def get_dataloaders(self):
        if self.TRIALS_SAMPLING_MODE is None:
            return super().get_dataloaders()

        from batchgenerators.dataloading.nondet_multi_threaded_augmenter import NonDetMultiThreadedAugmenter
        from batchgenerators.dataloading.single_threaded_augmenter import SingleThreadedAugmenter
        from nnunetv2.training.dataloading.nnunet_dataset import infer_dataset_class
        from nnunetv2.utilities.default_n_proc_DA import get_allowed_n_proc_DA
        try:
            from nnunetv2.training.dataloading.data_loader import nnUNetDataLoader as ValDataLoader
        except ImportError:
            from nnunetv2.training.dataloading.data_loader_3d import nnUNetDataLoader3D as ValDataLoader

        if self.dataset_class is None:
            self.dataset_class = infer_dataset_class(self.preprocessed_dataset_folder)

        patch_size = self.configuration_manager.patch_size
        deep_supervision_scales = self._get_deep_supervision_scales()
        rotation_for_DA, do_dummy_2d_data_aug, initial_patch_size, mirror_axes = (
            self.configure_rotation_dummyDA_mirroring_and_inital_patch_size()
        )

        tr_transforms = self.get_training_transforms(
            patch_size,
            rotation_for_DA,
            deep_supervision_scales,
            mirror_axes,
            do_dummy_2d_data_aug,
            use_mask_for_norm=self.configuration_manager.use_mask_for_norm,
            is_cascaded=self.is_cascaded,
            foreground_labels=self.label_manager.foreground_labels,
            regions=self.label_manager.foreground_regions if self.label_manager.has_regions else None,
            ignore_label=self.label_manager.ignore_label,
        )
        val_transforms = self.get_validation_transforms(
            deep_supervision_scales,
            is_cascaded=self.is_cascaded,
            foreground_labels=self.label_manager.foreground_labels,
            regions=self.label_manager.foreground_regions if self.label_manager.has_regions else None,
            ignore_label=self.label_manager.ignore_label,
        )

        dataset_tr, dataset_val = self.get_tr_and_val_datasets()
        target_spacing = tuple(float(s) for s in self.configuration_manager.spacing)

        # Instantiate InstanceAwareNNUNetDataLoader BEFORE NonDetMultiThreadedAugmenter forks workers!
        dl_tr = InstanceAwareNNUNetDataLoader(
            dataset_tr,
            self.batch_size,
            initial_patch_size,
            self.configuration_manager.patch_size,
            self.label_manager,
            oversample_foreground_percent=self.oversample_foreground_percent,
            sampling_probabilities=None,
            pad_sides=None,
            transforms=tr_transforms,
            probabilistic_oversampling=self.probabilistic_oversampling,
            sampling_mode=self.TRIALS_SAMPLING_MODE,
            target_spacing_zyx=target_spacing,
            v_median_mm3=self.TRIALS_V_MEDIAN_MM3,
        )
        dl_val = ValDataLoader(
            dataset_val,
            self.batch_size,
            self.configuration_manager.patch_size,
            self.configuration_manager.patch_size,
            self.label_manager,
            oversample_foreground_percent=self.oversample_foreground_percent,
            sampling_probabilities=None,
            pad_sides=None,
            transforms=val_transforms,
            probabilistic_oversampling=self.probabilistic_oversampling,
        )

        allowed_num_processes = get_allowed_n_proc_DA()
        if allowed_num_processes == 0:
            mt_gen_train = SingleThreadedAugmenter(dl_tr, None)
            mt_gen_val = SingleThreadedAugmenter(dl_val, None)
        else:
            mt_gen_train = NonDetMultiThreadedAugmenter(
                data_loader=dl_tr,
                transform=None,
                num_processes=allowed_num_processes,
                num_cached=max(6, allowed_num_processes // 2),
                seeds=None,
                pin_memory=self.device.type == "cuda",
                wait_time=0.002,
            )
            mt_gen_val = NonDetMultiThreadedAugmenter(
                data_loader=dl_val,
                transform=None,
                num_processes=max(1, allowed_num_processes // 2),
                num_cached=max(3, allowed_num_processes // 4),
                seeds=None,
                pin_memory=self.device.type == "cuda",
                wait_time=0.002,
            )

        _ = next(mt_gen_train)
        _ = next(mt_gen_val)
        return mt_gen_train, mt_gen_val


# --- Equal-Budget Ablation Ladder (250 epochs) ---

class nnUNetTrainer_TriALS_250ep(_TriALSBaseTrainer):
    TRIALS_NUM_EPOCHS = 250


class nnUNetTrainer_TriALS_OODAug_250ep(_TriALSBaseTrainer):
    TRIALS_NUM_EPOCHS = 250
    TRIALS_USE_OOD_AUG = True


class nnUNetTrainer_TriALS_InstUniform_250ep(_TriALSBaseTrainer):
    TRIALS_NUM_EPOCHS = 250
    TRIALS_USE_OOD_AUG = True
    TRIALS_SAMPLING_MODE = "uniform"


class nnUNetTrainer_TriALS_InstVol_250ep(_TriALSBaseTrainer):
    TRIALS_NUM_EPOCHS = 250
    TRIALS_USE_OOD_AUG = True
    TRIALS_SAMPLING_MODE = "inv_sqrt_vol"


class nnUNetTrainer_TriALS_InstVolBlob_250ep(_TriALSBaseTrainer):
    TRIALS_NUM_EPOCHS = 250
    TRIALS_USE_OOD_AUG = True
    TRIALS_SAMPLING_MODE = "inv_sqrt_vol"
    TRIALS_BLOB_WEIGHT = 0.5


# --- Full 5-Fold Production & Track B Fine-Tuning Variants ---

class nnUNetTrainer_TriALS_500ep(_TriALSBaseTrainer):
    TRIALS_NUM_EPOCHS = 500


class nnUNetTrainer_TriALS_OODAug_500ep(_TriALSBaseTrainer):
    TRIALS_NUM_EPOCHS = 500
    TRIALS_USE_OOD_AUG = True


class nnUNetTrainer_TriALS_InstUniform_500ep(_TriALSBaseTrainer):
    TRIALS_NUM_EPOCHS = 500
    TRIALS_USE_OOD_AUG = True
    TRIALS_SAMPLING_MODE = "uniform"


class nnUNetTrainer_TriALS_InstVol_500ep(_TriALSBaseTrainer):
    TRIALS_NUM_EPOCHS = 500
    TRIALS_USE_OOD_AUG = True
    TRIALS_SAMPLING_MODE = "inv_sqrt_vol"


class nnUNetTrainer_TriALS_InstVolBlobLight_250ep(_TriALSBaseTrainer):
    """Softer Blob Loss weight (0.25) preserving high lesion precision."""

    TRIALS_NUM_EPOCHS = 250
    TRIALS_USE_OOD_AUG = True
    TRIALS_SAMPLING_MODE = "inv_sqrt_vol"
    TRIALS_BLOB_WEIGHT = 0.25


class nnUNetTrainer_TriALS_InstVolBlobLight_500ep(_TriALSBaseTrainer):
    TRIALS_NUM_EPOCHS = 500
    TRIALS_USE_OOD_AUG = True
    TRIALS_SAMPLING_MODE = "inv_sqrt_vol"
    TRIALS_BLOB_WEIGHT = 0.25


class nnUNetTrainer_TriALS_InstVolBlobStrong_250ep(_TriALSBaseTrainer):
    """Higher foreground oversampling (0.50) + stronger Blob Loss (0.70) for small-lesion recall."""

    TRIALS_NUM_EPOCHS = 250
    TRIALS_USE_OOD_AUG = True
    TRIALS_SAMPLING_MODE = "inv_sqrt_vol"
    TRIALS_BLOB_WEIGHT = 0.70
    TRIALS_OVERSAMPLE_FG = 0.50


class nnUNetTrainer_TriALS_InstVolBlob_500ep(_TriALSBaseTrainer):
    TRIALS_NUM_EPOCHS = 500
    TRIALS_USE_OOD_AUG = True
    TRIALS_SAMPLING_MODE = "inv_sqrt_vol"
    TRIALS_BLOB_WEIGHT = 0.5


class nnUNetTrainer_TriALS_InstVolRaw_250ep(_TriALSBaseTrainer):
    """Raw HU CT (1-ch CTNormalization) + volume-weighted instance sampling + soft Blob Loss."""

    TRIALS_NUM_EPOCHS = 250
    TRIALS_SAMPLING_MODE = "inv_sqrt_vol"
    TRIALS_BLOB_WEIGHT = 0.25


class nnUNetTrainer_TriALS_InstVolRaw_500ep(_TriALSBaseTrainer):
    TRIALS_NUM_EPOCHS = 500
    TRIALS_SAMPLING_MODE = "inv_sqrt_vol"
    TRIALS_BLOB_WEIGHT = 0.25


class nnUNetTrainer_TriALS_InstVolRawBlob05_250ep(_TriALSBaseTrainer):
    """Raw HU CT + volume-weighted instance sampling + convex ROI Blob Loss (w=0.50)."""

    TRIALS_NUM_EPOCHS = 250
    TRIALS_SAMPLING_MODE = "inv_sqrt_vol"
    TRIALS_BLOB_WEIGHT = 0.50


class nnUNetTrainer_TriALS_InstVolRawBlob05_500ep(_TriALSBaseTrainer):
    TRIALS_NUM_EPOCHS = 500
    TRIALS_SAMPLING_MODE = "inv_sqrt_vol"
    TRIALS_BLOB_WEIGHT = 0.50


class nnUNetTrainer_TriALS_InstVolBlobAdd_250ep(_TriALSBaseTrainer):
    """Additive ROI Blob Loss (global + 0.5*blob) keeping 100% distant background suppression."""

    TRIALS_NUM_EPOCHS = 250
    TRIALS_USE_OOD_AUG = True
    TRIALS_SAMPLING_MODE = "inv_sqrt_vol"
    TRIALS_BLOB_WEIGHT = 0.5
    TRIALS_BLOB_ADDITIVE = True


class nnUNetTrainer_TriALS_InstVolBlobAdd_500ep(_TriALSBaseTrainer):
    TRIALS_NUM_EPOCHS = 500
    TRIALS_USE_OOD_AUG = True
    TRIALS_SAMPLING_MODE = "inv_sqrt_vol"
    TRIALS_BLOB_WEIGHT = 0.5
    TRIALS_BLOB_ADDITIVE = True


class nnUNetTrainer_TriALS_InstVolBlobRawAdd_250ep(_TriALSBaseTrainer):
    """Raw HU CT + inv-sqrt sampling + additive ROI Blob Loss (global + 0.5*blob)."""

    TRIALS_NUM_EPOCHS = 250
    TRIALS_SAMPLING_MODE = "inv_sqrt_vol"
    TRIALS_BLOB_WEIGHT = 0.5
    TRIALS_BLOB_ADDITIVE = True


class nnUNetTrainer_TriALS_InstVolBlobTopK10_250ep(_TriALSBaseTrainer):
    """Multi-window + OODAug + inv-sqrt sampling + convex Blob (0.5) + TopK-10% hard-negative CE."""

    TRIALS_NUM_EPOCHS = 250
    TRIALS_USE_OOD_AUG = True
    TRIALS_SAMPLING_MODE = "inv_sqrt_vol"
    TRIALS_BLOB_WEIGHT = 0.50
    TRIALS_TOPK_CE_PERCENT = 10.0


class nnUNetTrainer_TriALS_InstVolRawTopK10_250ep(_TriALSBaseTrainer):
    """Raw HU CT + inv-sqrt sampling + soft convex Blob (0.25) + TopK-10% hard-negative CE."""

    TRIALS_NUM_EPOCHS = 250
    TRIALS_SAMPLING_MODE = "inv_sqrt_vol"
    TRIALS_BLOB_WEIGHT = 0.25
    TRIALS_TOPK_CE_PERCENT = 10.0


class nnUNetTrainer_TriALS_TopK10_250ep(_TriALSBaseTrainer):
    """Controlled baseline + TopK-10% hard-negative CE (no Blob Loss) for precision ablation."""

    TRIALS_NUM_EPOCHS = 250
    TRIALS_TOPK_CE_PERCENT = 10.0


class nnUNetTrainer_TriALS_InstVolBlob_FT250ep(_TriALSBaseTrainer):
    """Lower initial LR (1e-3) for fine-tuning pretrained 3D backbones (e.g., nnFoundationCNN)."""

    TRIALS_NUM_EPOCHS = 250
    TRIALS_INITIAL_LR = 1e-3
    TRIALS_USE_OOD_AUG = True
    TRIALS_SAMPLING_MODE = "inv_sqrt_vol"
    TRIALS_BLOB_WEIGHT = 0.5
