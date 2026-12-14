"""Group02 segmentation model wrapper for official TriALS Docker submission.

Supports:
- Multi-model cross-representation / multi-scale ensembles (`models: [...]`) with exact
  probability fusion rules (`arith`, `geom`, `hybrid`) and optional per-model Contrast-TTA
  (`contrast_tta_shifts_hu`, e.g. `[-12.0, 0.0, 12.0]`).
- Shared physics-based multi-window transform (`trials_g02.data.windowing`) matching training.
- Optional Training-Free Dual-Paradigm Cross-Verification & 1mm Liver-Overlap Gating (`dual_verify`,
  using TA-approved frozen public AbdomenAtlas AtlasNet-9241 in a single fast no-mirroring pass
  yielding both the 1mm liver anatomical prior and 9,241-scan zero-shot lesion calibration).
- Auto-adaptive GPU/CPU policy + sequential `low_vram` loading to keep peak VRAM < 14 GiB.
- Strictly binary `{0, 1}` uint8 output masks matching the exact official TriALS contract.
"""

from __future__ import annotations

import gc
import json
import os
from dataclasses import fields as dataclass_fields
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import nibabel as nib
import numpy as np
from scipy import ndimage
from scipy.ndimage import binary_dilation, binary_fill_holes
import torch
import torch.nn.functional as F

from trials_g02.data.windowing import DEFAULT_WINDOWS, apply_multi_window
from trials_g02.postprocess.dual_verify import DualVerifyConfig, apply_dual_verify_single
from trials_g02.postprocess.hysteresis import HysteresisConfig, hysteresis_postprocess


DEFAULT_CONFIG: Dict[str, Any] = {
    "nnunet_model_dir": "/user/nnUNet_results",
    "dataset_name": "Dataset502_TriALS_Venous_MW",
    "trainer_plans_cfg": "nnUNetTrainer_TriALS_InstVolBlob_250ep__nnUNetResEncUNetMPlans__3d_fullres",
    "checkpoint_name": "checkpoint_final.pth",
    "folds_gpu": [0, 1, 2, 3, 4],
    "folds_cpu": [0],
    "input_mode": "multiwindow",
    "tile_step_size_gpu": 0.5,
    "tile_step_size_cpu": 0.6,
    "fusion": "arith",
    "low_vram": False,
    "use_hysteresis": True,
    "hysteresis": {
        "tau_seed": 0.60,
        "tau_grow": 0.15,
        "min_z_span": 1,
        "min_volume_mm3": 80.0,
        "fill_holes": True,
        "high_conf_rescue": 1.01,
        "close_iters": 1,
        "min_rel_vol_ratio": 0.003,
    },
    "use_dual_verify": False,
}


def fuse_probabilities(
    prob_list: Sequence[np.ndarray],
    weights: Sequence[float],
    fusion: str = "arith",
) -> np.ndarray:
    """Fuse foreground probability volumes using arith, geom, or 0.5*(arith+geom) hybrid."""
    if not prob_list:
        raise ValueError("prob_list must be non-empty.")
    if len(prob_list) != len(weights):
        raise ValueError(f"Expected {len(prob_list)} weights, got {len(weights)}.")
    if fusion not in ("arith", "geom", "hybrid"):
        raise ValueError(f"Unsupported fusion mode: {fusion!r}")
    w_sum = float(sum(weights))
    if w_sum <= 0.0:
        raise ValueError(f"Weights must sum to a positive number, got {weights}.")
    norm_w = [float(w) / w_sum for w in weights]
    if len(prob_list) == 1:
        return np.asarray(prob_list[0], dtype=np.float32)

    arith: Optional[np.ndarray] = None
    log_geom: Optional[np.ndarray] = None
    for p, w in zip(prob_list, norm_w):
        pf = np.asarray(p, dtype=np.float32)
        if fusion in ("arith", "hybrid"):
            arith = (pf * w) if arith is None else (arith + pf * w)
        if fusion in ("geom", "hybrid"):
            lp = np.log(np.clip(pf, 1e-6, 1.0)) * w
            log_geom = lp if log_geom is None else (log_geom + lp)
    if fusion == "arith":
        assert arith is not None
        return arith
    if fusion == "geom":
        assert log_geom is not None
        return np.exp(log_geom, dtype=np.float32)
    assert arith is not None and log_geom is not None
    return (0.5 * arith + 0.5 * np.exp(log_geom, dtype=np.float32)).astype(np.float32)


def _filter_dataclass_kwargs(cls: type, raw: Dict[str, Any]) -> Dict[str, Any]:
    valid = {f.name for f in dataclass_fields(cls)}
    return {k: v for k, v in raw.items() if k in valid}


def _resample_atlas_probs_to_native_xyz(
    probs_cropped_gpu: torch.Tensor,
    plans_manager: Any,
    properties: Dict[str, Any],
) -> np.ndarray:
    """Resample (C, X, Y, Z) cropped AtlasNet probs back to exact native NIfTI (C, nx, ny, nz) grid."""
    shape_before_crop = tuple(int(v) for v in properties["shape_before_cropping"])
    bbox = properties["bbox_used_for_cropping"]
    shape_after_crop = tuple(int(b[1] - b[0]) for b in bbox)

    resampled = (
        F.interpolate(
            probs_cropped_gpu.unsqueeze(0).float(),
            size=shape_after_crop,
            mode="trilinear",
            align_corners=False,
        )
        .squeeze(0)
        .cpu()
        .numpy()
    )

    c = resampled.shape[0]
    full = np.zeros((c, *shape_before_crop), dtype=np.float32)
    slicer = (slice(None),) + tuple(slice(b[0], b[1]) for b in bbox)
    full[slicer] = resampled
    full = full.transpose([0] + [i + 1 for i in plans_manager.transpose_backward])

    nib_stuff = properties["nibabel_stuff"]
    reoriented_aff = nib_stuff["reoriented_affine"]
    orig_aff = nib_stuff["original_affine"]
    orig_ornt = nib.io_orientation(orig_aff)

    out_channels = []
    for ch in range(c):
        vol_ras = full[ch].transpose(2, 1, 0)
        vol_nib = nib.Nifti1Image(vol_ras, affine=reoriented_aff).as_reoriented(orig_ornt)
        out_channels.append(np.asarray(vol_nib.dataobj, dtype=np.float32))
    return np.stack(out_channels, axis=0)


class MySegmentation:
    def __init__(
        self,
        config_path: str | None = None,
        predictor: Any = None,
        predictors: Optional[Sequence[Any]] = None,
    ) -> None:
        cfg_file = Path(config_path) if config_path else Path(__file__).parent / "inference_config.json"
        cfg = dict(DEFAULT_CONFIG)
        if cfg_file.exists():
            with open(cfg_file, "r", encoding="utf-8") as f:
                loaded = json.load(f)
            cfg.update(loaded)
        self.cfg = cfg

        h_cfg = cfg.get("hysteresis", {})
        self.hysteresis_cfg = HysteresisConfig(**_filter_dataclass_kwargs(HysteresisConfig, h_cfg))
        self.use_dual_verify = bool(cfg.get("use_dual_verify", False))
        dv_cfg = cfg.get("dual_verify", {})
        self.dual_verify_cfg = DualVerifyConfig(**_filter_dataclass_kwargs(DualVerifyConfig, dv_cfg))
        self.atlas_prior_dir = Path(cfg.get("atlas_prior_dir", "/user/atlasnet_prior"))

        self.use_cuda = torch.cuda.is_available()
        self.fusion = str(cfg.get("fusion", "arith"))
        self.low_vram = bool(cfg.get("low_vram", False))

        if "models" in cfg and cfg["models"]:
            self.model_specs: List[Dict[str, Any]] = [self._resolve_spec(m) for m in cfg["models"]]
        else:
            self.model_specs = [self._resolve_spec(cfg)]
        self.weights: List[float] = [float(m.get("weight", 1.0)) for m in self.model_specs]

        if predictors is not None:
            if len(predictors) != len(self.model_specs):
                raise ValueError(f"len(predictors)={len(predictors)} != len(model_specs)={len(self.model_specs)}")
            self.predictors: List[Optional[Any]] = list(predictors)
            self.predictor = self.predictors[0]
            return

        if predictor is not None:
            self.predictors = [predictor]
            self.model_specs = self.model_specs[:1]
            self.weights = [1.0]
            self.predictor = predictor
            return

        if self.low_vram and len(self.model_specs) > 1:
            self.predictors = [None] * len(self.model_specs)
            self.predictor = None
            print(
                f"[MySegmentation] low_vram=True with {len(self.model_specs)} models "
                f"(fusion={self.fusion}, dual_verify={self.use_dual_verify}); predictors load sequentially."
            )
        else:
            self.predictors = [self._build_predictor(spec) for spec in self.model_specs]
            self.predictor = self.predictors[0]

    def _resolve_spec(self, spec: Dict[str, Any]) -> Dict[str, Any]:
        base = self.cfg
        return {
            "nnunet_model_dir": spec.get("nnunet_model_dir", base["nnunet_model_dir"]),
            "dataset_name": spec["dataset_name"],
            "trainer_plans_cfg": spec["trainer_plans_cfg"],
            "checkpoint_name": spec.get("checkpoint_name", base.get("checkpoint_name", "checkpoint_final.pth")),
            "folds_gpu": spec.get("folds_gpu", base.get("folds_gpu", [0, 1, 2, 3, 4])),
            "folds_cpu": spec.get("folds_cpu", base.get("folds_cpu", [0])),
            "input_mode": spec.get("input_mode", base.get("input_mode", "multiwindow")),
            "tile_step_size_gpu": float(spec.get("tile_step_size_gpu", base.get("tile_step_size_gpu", 0.5))),
            "tile_step_size_cpu": float(spec.get("tile_step_size_cpu", base.get("tile_step_size_cpu", 0.6))),
            "weight": float(spec.get("weight", 1.0)),
            "contrast_tta_shifts_hu": list(spec.get("contrast_tta_shifts_hu", [0.0])),
            "contrast_tta_weights": list(spec.get("contrast_tta_weights", [1.0])),
        }

    def _build_predictor(self, spec: Dict[str, Any]) -> Any:
        from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor

        device = torch.device("cuda", 0) if self.use_cuda else torch.device("cpu")
        folds = tuple(spec["folds_gpu"] if self.use_cuda else spec["folds_cpu"])
        tile_step = float(spec["tile_step_size_gpu"] if self.use_cuda else spec["tile_step_size_cpu"])
        use_mirroring = bool(self.use_cuda)

        print(
            f"[MySegmentation] Loading {spec['dataset_name']}/{spec['trainer_plans_cfg']} "
            f"(device={device}, mode={spec['input_mode']}, folds={folds}, "
            f"mirroring={use_mirroring}, step={tile_step}, weight={spec['weight']})"
        )
        pred = nnUNetPredictor(
            tile_step_size=tile_step,
            use_gaussian=True,
            use_mirroring=use_mirroring,
            perform_everything_on_device=self.use_cuda,
            device=device,
            verbose=False,
            verbose_preprocessing=False,
            allow_tqdm=False,
        )
        model_folder = os.path.join(spec["nnunet_model_dir"], spec["dataset_name"], spec["trainer_plans_cfg"])
        pred.initialize_from_trained_model_folder(
            model_folder,
            use_folds=folds,
            checkpoint_name=spec["checkpoint_name"],
        )
        return pred

    @staticmethod
    def _prepare_input(image_np: np.ndarray, input_mode: str, delta_hu: float = 0.0) -> np.ndarray:
        """Convert (1, Z, Y, X) CT volume to expected model channels with optional Contrast-TTA HU shift."""
        vol_3d = image_np[0] if image_np.ndim == 4 else image_np
        vol = vol_3d.astype(np.float32, copy=True)
        if abs(delta_hu) > 1e-6:
            tissue = (vol > -250.0) & (vol < 600.0)
            vol[tissue] += float(delta_hu)
        if input_mode == "raw":
            return vol[None, ...]
        if input_mode == "multiwindow":
            return apply_multi_window(vol, DEFAULT_WINDOWS)
        raise ValueError(f"Unsupported input_mode: {input_mode}")

    @torch.inference_mode()
    def _predict_frozen_atlasnet_prior(
        self, ct_path: str, expected_zyx_shape: Tuple[int, int, int]
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """Run one fast no-mirroring pass of frozen public AbdomenAtlas AtlasNet-9241.

        Returns `(liver_mask_dilated_zyx, prob_lesion_zyx)` aligned 100% voxel-for-voxel with SimpleITKIO (Z, Y, X).
        """
        if not self.atlas_prior_dir.is_dir():
            print(f"[MySegmentation] Warning: atlas_prior_dir missing ({self.atlas_prior_dir}); falling back to no prior.")
            return None, None

        from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor

        device = torch.device("cuda", 0) if self.use_cuda else torch.device("cpu")
        pred = nnUNetPredictor(
            tile_step_size=0.5,
            use_gaussian=True,
            use_mirroring=False,
            perform_everything_on_device=self.use_cuda,
            device=device,
            verbose=False,
            verbose_preprocessing=False,
            allow_tqdm=False,
        )
        safe = [
            (np.core.multiarray.scalar, "numpy._core.multiarray.scalar"),
            np.dtype,
            type(np.dtype(np.float64)),
            type(np.dtype(np.float32)),
        ]
        try:
            with torch.serialization.safe_globals(safe):
                pred.initialize_from_trained_model_folder(
                    str(self.atlas_prior_dir), use_folds=("all",), checkpoint_name="checkpoint_final.pth"
                )
            # Cast fp16-stored frozen weights cleanly to fp32 (autocast handles fast fp16 compute on GPU)
            state_fp32 = {k: (v.float() if v.is_floating_point() else v) for k, v in pred.list_of_parameters[0].items()}
            pred.network.load_state_dict(state_fp32, strict=True)
            pred.network.to(device).eval()
            del pred.list_of_parameters, state_fp32

            cfg = pred.configuration_manager
            pre = cfg.preprocessor_class(verbose=False)
            vol, _, props = pre.run_case([str(ct_path)], None, pred.plans_manager, cfg, pred.dataset_json)
            data = torch.from_numpy(vol).to(device)
            del vol

            logits = pred.predict_sliding_window_return_logits(data)
            order = pred.label_manager.regions_class_order
            idx_liver = order.index(14)
            idx_lesion = order.index(23)
            sel = torch.stack(
                [logits[idx_liver].float().sigmoid(), logits[idx_lesion].float().sigmoid()],
                dim=0,
            )
            del logits, data
            native_xyz = _resample_atlas_probs_to_native_xyz(sel, pred.plans_manager, props)
            del sel

            liver_prob_xyz = native_xyz[0]
            lesion_prob_xyz = native_xyz[1]
            # Exact same 1mm liver mask post-processing + 4-voxel capsule dilation as offline validation!
            lm = liver_prob_xyz >= 0.35
            cc, n_cc = ndimage.label(lm)
            if n_cc > 0:
                counts = np.bincount(cc.ravel())[1:]
                keep_cc = np.where(counts >= max(1000, 0.15 * counts.max()))[0] + 1
                lm = binary_fill_holes(np.isin(cc, keep_cc))
            liv_dil_xyz = binary_dilation(lm, iterations=4) if lm.any() else None

            liv_zyx = np.ascontiguousarray(liv_dil_xyz.transpose(2, 1, 0)) if liv_dil_xyz is not None else None
            fm_zyx = np.ascontiguousarray(lesion_prob_xyz.transpose(2, 1, 0)).astype(np.float32)

            if fm_zyx.shape != expected_zyx_shape:
                raise RuntimeError(f"AtlasNet prior shape {fm_zyx.shape} != expected {expected_zyx_shape}")
            return liv_zyx, fm_zyx
        finally:
            del pred
            gc.collect()
            if self.use_cuda:
                torch.cuda.empty_cache()

    def process_image(self, image_np: np.ndarray, properties: Dict[str, Any]) -> np.ndarray:
        """Segment a single portal venous CT volume -> binary uint8 {0, 1} mask of shape (Z, Y, X)."""
        use_hyst = bool(self.cfg.get("use_hysteresis", True))
        if len(self.model_specs) == 1 and not use_hyst and not self.use_dual_verify and self.predictors[0] is not None:
            model_input = self._prepare_input(image_np, self.model_specs[0]["input_mode"])
            pred = self.predictors[0].predict_single_npy_array(model_input, properties, None, None, False)
            return (pred == 1).astype(np.uint8)

        prepared_cache: Dict[Tuple[str, float], np.ndarray] = {}
        fg_probs: List[np.ndarray] = []
        for idx, spec in enumerate(self.model_specs):
            mode = spec["input_mode"]
            shifts = spec.get("contrast_tta_shifts_hu", [0.0])
            sweights = spec.get("contrast_tta_weights", [1.0] * len(shifts))
            if not self.use_cuda:
                shifts, sweights = [0.0], [1.0]  # Fast CPU fallback

            pred_obj = self.predictors[idx]
            ephemeral = pred_obj is None
            if ephemeral:
                pred_obj = self._build_predictor(spec)
            try:
                view_probs = []
                for dhu in shifts:
                    ckey = (mode, float(dhu))
                    if ckey not in prepared_cache:
                        prepared_cache[ckey] = self._prepare_input(image_np, mode, delta_hu=float(dhu))
                    _, probs = pred_obj.predict_single_npy_array(
                        prepared_cache[ckey], properties, None, None, True
                    )
                    view_probs.append(np.asarray(probs[1] if probs.ndim == 4 else probs, dtype=np.float32))
                fg_probs.append(fuse_probabilities(view_probs, sweights, fusion="arith"))
            finally:
                if ephemeral:
                    del pred_obj
                    gc.collect()
                    if self.use_cuda:
                        torch.cuda.empty_cache()

        fused = fuse_probabilities(fg_probs, self.weights, fusion=self.fusion)
        sp = tuple(float(s) for s in properties.get("spacing", (1.0, 1.0, 1.0)))

        # Training-Free Dual-Paradigm Cross-Verification & 1mm Liver-Overlap Gating (v5)
        if self.use_dual_verify:
            ct_hu = image_np[0] if image_np.ndim == 4 else image_np
            src_path = properties.get("source_image_path")
            liv_zyx, fm_zyx = (
                self._predict_frozen_atlasnet_prior(src_path, fused.shape)
                if (src_path and self.use_cuda and self.atlas_prior_dir.is_dir())
                else (None, None)
            )
            return apply_dual_verify_single(
                fused,
                spacing=sp,
                cfg=self.dual_verify_cfg,
                ct_hu=ct_hu,
                liver_mask_1mm=liv_zyx,
                prob_fm=fm_zyx,
                z_axis=0,
            )

        if use_hyst:
            return hysteresis_postprocess(fused, spacing=sp, config=self.hysteresis_cfg, z_axis=0)
        return (fused >= 0.5).astype(np.uint8)
