"""Group02 segmentation model wrapper for official TriALS Docker submission.

Key features:
- Supports BOTH single-model config (backward-compatible) and multi-model cross-representation /
  multi-scale ensembles (`models: [...]`) with bit-for-bit identical probability fusion rules
  (`arith`, `geom`, `hybrid`) matching `scripts/eval_ensemble.py`.
- Shared physics-based multi-window transform (`trials_g02.data.windowing`) matching training.
- Auto-adaptive GPU/CPU policy: full multi-fold + TTA on CUDA GPU; safe single-fold no-TTA
  fallback on CPU; optional `low_vram` mode that loads/frees one model at a time.
- Metric-aligned 3D hysteresis (v1/v2/v3) post-processing returning strictly binary {0, 1} uint8.
"""

from __future__ import annotations

import gc
import json
import os
import tempfile
from dataclasses import fields as dataclass_fields
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from trials_g02.data.liver_roi import (
    component_liver_gate,
    compute_liver_bbox,
    compute_liver_sdm,
    crop_to_bbox,
    run_totalsegmentator_liver,
    uncrop_from_bbox,
)
from trials_g02.data.windowing import DEFAULT_WINDOWS, apply_multi_window
from trials_g02.postprocess.hysteresis import HysteresisConfig, hysteresis_postprocess


DEFAULT_CONFIG: Dict[str, Any] = {
    "nnunet_model_dir": "/user/nnUNet_results",
    "dataset_name": "Dataset502_TriALS_Venous_MW",
    "trainer_plans_cfg": "nnUNetTrainer_TriALS_InstVolBlob_250ep__nnUNetResEncUNetMPlans__3d_fullres",
    "checkpoint_name": "checkpoint_final.pth",
    "folds_gpu": [0, 1, 2, 3, 4],
    "folds_cpu": [0],
    "input_mode": "multiwindow",  # "raw" (1-ch HU), "multiwindow" (3-ch), or "multiwindow_sdm" (4-ch)
    "liver_crop_margin_mm": 0.0,  # >0 enables reversible Stage-1 liver bbox cropping (e.g., 25.0 for SSL507)
    "use_liver_gate": False,  # Component-touch LiverGate after Hysteresis (zero recall loss on 80/80 audit)
    "liver_gate_dilate_mm": 10.0,
    "totalseg_fast": True,
    "tile_step_size_gpu": 0.5,
    "tile_step_size_cpu": 0.6,
    "fusion": "arith",  # "arith" | "geom" | "hybrid" (used when `models` list is provided)
    "low_vram": False,  # If True, sequentially initialize/release predictors per case
    "use_hysteresis": True,
    "hysteresis": {
        "tau_seed": 0.65,
        "tau_grow": 0.40,
        "min_z_span": 2,
        "min_volume_mm3": 15.0,
        "fill_holes": True,
        "high_conf_rescue": 0.85,
    },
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


def _filter_hysteresis_kwargs(raw: Dict[str, Any]) -> Dict[str, Any]:
    valid = {f.name for f in dataclass_fields(HysteresisConfig)}
    return {k: v for k, v in raw.items() if k in valid}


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
        self.hysteresis_cfg = HysteresisConfig(**_filter_hysteresis_kwargs(h_cfg))
        self.use_cuda = torch.cuda.is_available()
        self.fusion = str(cfg.get("fusion", "arith"))
        self.low_vram = bool(cfg.get("low_vram", False))

        # Normalize model specs to a list (handles both legacy single-model & multi-model configs)
        if "models" in cfg and cfg["models"]:
            self.model_specs: List[Dict[str, Any]] = [self._resolve_spec(m) for m in cfg["models"]]
        else:
            self.model_specs = [self._resolve_spec(cfg)]
        self.weights: List[float] = [float(m.get("weight", 1.0)) for m in self.model_specs]

        if predictors is not None:
            if len(predictors) != len(self.model_specs):
                raise ValueError(
                    f"len(predictors)={len(predictors)} != len(model_specs)={len(self.model_specs)}"
                )
            self.predictors: List[Optional[Any]] = list(predictors)
            self.predictor = self.predictors[0]
            return

        if predictor is not None:
            # Backward-compatible unit-test hook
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
                f"(fusion={self.fusion}); predictors will load sequentially per volume."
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
            "liver_crop_margin_mm": float(spec.get("liver_crop_margin_mm", base.get("liver_crop_margin_mm", 0.0))),
            "tile_step_size_gpu": float(spec.get("tile_step_size_gpu", base.get("tile_step_size_gpu", 0.5))),
            "tile_step_size_cpu": float(spec.get("tile_step_size_cpu", base.get("tile_step_size_cpu", 0.6))),
            "weight": float(spec.get("weight", 1.0)),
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
    def _prepare_input(
        image_np: np.ndarray,
        input_mode: str,
        liver_mask: Optional[np.ndarray] = None,
        spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0),
    ) -> np.ndarray:
        """Convert (1, Z, Y, X) CT volume to expected model channels."""
        if input_mode == "raw":
            if image_np.ndim == 3:
                return image_np[None, ...].astype(np.float32, copy=False)
            return image_np.astype(np.float32, copy=False)
        if input_mode == "multiwindow":
            vol_3d = image_np[0] if image_np.ndim == 4 else image_np
            return apply_multi_window(vol_3d.astype(np.float32, copy=False), DEFAULT_WINDOWS)
        if input_mode == "multiwindow_sdm":
            vol_3d = image_np[0] if image_np.ndim == 4 else image_np
            mw = apply_multi_window(vol_3d.astype(np.float32, copy=False), DEFAULT_WINDOWS)
            if liver_mask is not None and np.any(liver_mask > 0):
                sdm = compute_liver_sdm(liver_mask, spacing=spacing)
            else:
                sdm = np.full(vol_3d.shape, 0.5, dtype=np.float32)
            return np.concatenate([mw, sdm[None, ...]], axis=0)
        raise ValueError(f"Unsupported input_mode: {input_mode}")

    def _needs_liver_mask(self) -> bool:
        if bool(self.cfg.get("use_liver_gate", False)):
            return True
        return any(
            float(s.get("liver_crop_margin_mm", 0.0)) > 0.0 or s.get("input_mode") == "multiwindow_sdm"
            for s in self.model_specs
        )

    def _obtain_liver_mask(
        self,
        expected_shape: Tuple[int, int, int],
        input_nii_path: Optional[str],
        liver_mask: Optional[np.ndarray],
    ) -> Optional[np.ndarray]:
        """Obtain binary liver mask aligned to SimpleITKIO (Z, Y, X) layout, offline & fail-safe."""
        if liver_mask is not None:
            lm = (np.asarray(liver_mask) > 0).astype(np.uint8)
            return lm if lm.shape == expected_shape and np.any(lm) else None
        if not input_nii_path or not self._needs_liver_mask():
            return None
        try:
            from nnunetv2.imageio.simpleitk_reader_writer import SimpleITKIO

            with tempfile.TemporaryDirectory(prefix="ts_liver_") as tmpd:
                out_mask = Path(tmpd) / "liver_mask.nii.gz"
                run_totalsegmentator_liver(
                    input_nii=Path(input_nii_path),
                    output_mask_nii=out_mask,
                    fast=bool(self.cfg.get("totalseg_fast", True)),
                    device="gpu" if self.use_cuda else "cpu",
                )
                lm_arr, _ = SimpleITKIO().read_seg(str(out_mask))
                lm = (lm_arr[0] > 0).astype(np.uint8)
                if lm.shape == expected_shape and np.any(lm):
                    return lm
                print(
                    f"[MySegmentation WARN] Liver mask empty or shape mismatch "
                    f"({lm.shape} vs {expected_shape}); falling back to full volume."
                )
        except Exception as exc:
            print(f"[MySegmentation WARN] Stage-1 TotalSegmentator failed ({exc}); falling back to full volume.")
        return None

    def process_image(
        self,
        image_np: np.ndarray,
        properties: Dict[str, Any],
        input_nii_path: Optional[str] = None,
        liver_mask: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Segment a single portal venous CT volume -> binary uint8 {0, 1} mask of shape (Z, Y, X)."""
        full_shape = tuple(int(s) for s in (image_np.shape[1:] if image_np.ndim == 4 else image_np.shape))
        sp = tuple(float(s) for s in properties.get("spacing", (1.0, 1.0, 1.0)))
        use_hyst = bool(self.cfg.get("use_hysteresis", True))
        use_liver_gate = bool(self.cfg.get("use_liver_gate", False))

        lm = self._obtain_liver_mask(full_shape, input_nii_path=input_nii_path, liver_mask=liver_mask)

        if (
            len(self.model_specs) == 1
            and not use_hyst
            and not use_liver_gate
            and float(self.model_specs[0].get("liver_crop_margin_mm", 0.0)) <= 0.0
            and self.predictors[0] is not None
        ):
            model_input = self._prepare_input(
                image_np, self.model_specs[0]["input_mode"], liver_mask=lm, spacing=sp
            )
            pred = self.predictors[0].predict_single_npy_array(model_input, properties, None, None, False)
            # Binary model outputs 1 for lesion (explicitly avoids raw template's `== 2` bug!)
            return (pred == 1).astype(np.uint8)

        # Cache prepared inputs by input_mode when multiple models share raw or multiwindow
        prepared_cache: Dict[str, np.ndarray] = {}
        bbox_cache: Dict[float, Tuple[slice, slice, slice]] = {}
        fg_probs: List[np.ndarray] = []

        for idx, spec in enumerate(self.model_specs):
            mode = spec["input_mode"]
            if mode not in prepared_cache:
                prepared_cache[mode] = self._prepare_input(image_np, mode, liver_mask=lm, spacing=sp)
            model_input = prepared_cache[mode]
            margin_mm = float(spec.get("liver_crop_margin_mm", 0.0))
            crop_bbox: Optional[Tuple[slice, slice, slice]] = None
            if margin_mm > 0.0 and lm is not None:
                if margin_mm not in bbox_cache:
                    bbox_cache[margin_mm] = compute_liver_bbox(lm, spacing=sp, margin_mm=margin_mm)
                crop_bbox = bbox_cache[margin_mm]
                model_input = np.ascontiguousarray(crop_to_bbox(model_input, crop_bbox))

            pred_obj = self.predictors[idx]
            ephemeral = pred_obj is None
            if ephemeral:
                pred_obj = self._build_predictor(spec)
            try:
                _, probs = pred_obj.predict_single_npy_array(
                    model_input, properties, None, None, True
                )
                fg = np.asarray(probs[1] if probs.ndim == 4 else probs, dtype=np.float32)
                if crop_bbox is not None:
                    fg = uncrop_from_bbox(fg, full_shape, crop_bbox)
                fg_probs.append(fg)
            finally:
                if ephemeral:
                    del pred_obj
                    gc.collect()
                    if self.use_cuda:
                        torch.cuda.empty_cache()

        fused = fuse_probabilities(fg_probs, self.weights, fusion=self.fusion)
        if use_hyst:
            # SimpleITKIO stores `spacing` in (Z, Y, X) matching image_np[0] axis order
            pred_bin = hysteresis_postprocess(
                fused,
                spacing=sp,
                config=self.hysteresis_cfg,
                z_axis=0,
            )
        else:
            pred_bin = (fused >= 0.5).astype(np.uint8)

        if use_liver_gate and lm is not None and np.any(pred_bin):
            dilate_mm = float(self.cfg.get("liver_gate_dilate_mm", 10.0))
            pred_bin, _, _ = component_liver_gate(pred_bin, lm, spacing=sp, dilate_mm=dilate_mm)
        return (pred_bin > 0).astype(np.uint8, copy=False)
