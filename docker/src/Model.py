"""Group02 segmentation model wrapper for official TriALS Docker submission.

Key features:
- Reads `inference_config.json` (model folder, mode: raw | multiwindow, folds, hysteresis config).
- Shared physics-based multi-window transform (`trials_g02.data.windowing`) matching training bit-for-bit.
- Auto-adaptive GPU/CPU policy: full multi-fold + TTA on CUDA GPU; safe single-fold no-TTA fallback on CPU.
- Metric-aligned 3D hysteresis & physical-prior post-processing returning strictly binary {0, 1} uint8.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import torch

from trials_g02.data.windowing import DEFAULT_WINDOWS, apply_multi_window
from trials_g02.postprocess.hysteresis import HysteresisConfig, hysteresis_postprocess


DEFAULT_CONFIG: Dict[str, Any] = {
    "nnunet_model_dir": "/user/nnUNet_results",
    "dataset_name": "Dataset502_TriALS_Venous_MW",
    "trainer_plans_cfg": "nnUNetTrainer_TriALS_InstVolBlob_500ep__nnUNetResEncUNetMPlans__3d_fullres",
    "checkpoint_name": "checkpoint_final.pth",
    "folds_gpu": [0, 1, 2, 3, 4],
    "folds_cpu": [0],
    "input_mode": "multiwindow",  # "raw" (1-ch HU) or "multiwindow" (3-ch physical HU windows)
    "tile_step_size_gpu": 0.5,
    "tile_step_size_cpu": 0.6,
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


class MySegmentation:
    def __init__(self, config_path: str | None = None, predictor: Any = None) -> None:
        cfg_file = Path(config_path) if config_path else Path(__file__).parent / "inference_config.json"
        cfg = dict(DEFAULT_CONFIG)
        if cfg_file.exists():
            with open(cfg_file, "r", encoding="utf-8") as f:
                loaded = json.load(f)
            cfg.update(loaded)
        self.cfg = cfg

        h_cfg = cfg.get("hysteresis", {})
        self.hysteresis_cfg = HysteresisConfig(**h_cfg)
        self.use_cuda = torch.cuda.is_available()

        if predictor is not None:
            # Allows clean unit testing with a mock predictor without GPU weights
            self.predictor = predictor
            return

        from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor

        device = torch.device("cuda", 0) if self.use_cuda else torch.device("cpu")
        folds = tuple(cfg["folds_gpu"] if self.use_cuda else cfg["folds_cpu"])
        tile_step = float(cfg["tile_step_size_gpu"] if self.use_cuda else cfg["tile_step_size_cpu"])
        use_mirroring = bool(self.use_cuda)

        print(
            f"[MySegmentation] device={device}, mode={cfg['input_mode']}, "
            f"folds={folds}, mirroring={use_mirroring}, step={tile_step}"
        )
        self.predictor = nnUNetPredictor(
            tile_step_size=tile_step,
            use_gaussian=True,
            use_mirroring=use_mirroring,
            perform_everything_on_device=self.use_cuda,
            device=device,
            verbose=False,
            verbose_preprocessing=False,
            allow_tqdm=False,
        )
        model_folder = os.path.join(cfg["nnunet_model_dir"], cfg["dataset_name"], cfg["trainer_plans_cfg"])
        self.predictor.initialize_from_trained_model_folder(
            model_folder,
            use_folds=folds,
            checkpoint_name=cfg["checkpoint_name"],
        )

    def _prepare_input(self, image_np: np.ndarray) -> np.ndarray:
        """Convert (1, Z, Y, X) CT volume to expected model channels."""
        if self.cfg["input_mode"] == "raw":
            return image_np.astype(np.float32, copy=False)
        if self.cfg["input_mode"] == "multiwindow":
            vol_3d = image_np[0] if image_np.ndim == 4 else image_np
            return apply_multi_window(vol_3d.astype(np.float32, copy=False), DEFAULT_WINDOWS)
        raise ValueError(f"Unsupported input_mode: {self.cfg['input_mode']}")

    def process_image(self, image_np: np.ndarray, properties: Dict[str, Any]) -> np.ndarray:
        """Segment a single portal venous CT volume -> binary uint8 {0, 1} mask of shape (Z, Y, X)."""
        model_input = self._prepare_input(image_np)

        if self.cfg.get("use_hysteresis", True):
            _, probs = self.predictor.predict_single_npy_array(
                model_input, properties, None, None, True
            )
            # probs has shape (C, Z, Y, X); lesion class is index 1 in binary {0: bg, 1: lesion}
            fg_prob = np.asarray(probs[1] if probs.ndim == 4 else probs, dtype=np.float32)
            # SimpleITKIO stores `spacing` in (Z, Y, X) matching image_np[0] axis order
            sp = tuple(float(s) for s in properties.get("spacing", (1.0, 1.0, 1.0)))
            return hysteresis_postprocess(
                fg_prob,
                spacing=sp,
                config=self.hysteresis_cfg,
                z_axis=0,
            )

        pred = self.predictor.predict_single_npy_array(
            model_input, properties, None, None, False
        )
        # Binary model outputs 1 for lesion (explicitly avoids raw template's `== 2` bug!)
        return (pred == 1).astype(np.uint8)
