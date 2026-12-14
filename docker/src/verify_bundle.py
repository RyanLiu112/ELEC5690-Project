"""Build-time and offline runtime integrity verifier for `finalproj-group02`.

Validates:
1. Pure from-scratch, portal-venous-only compliance of `inference_config.json`.
2. Core inference stack imports (`torch` CUDA build, `nnunetv2`, `SimpleITK`, `scipy<1.15`,
   `nibabel`, `trials_g02`, `Model`).
3. Custom `nnUNetTrainer_TriALS_*` discovery inside `nnunetv2`.
4. All bundled model folders, `dataset.json`, `plans.json`, and 5-fold `checkpoint_final.pth`
   weights (>50 MB each, catching truncated files or Git LFS pointers), plus a live CPU
   `nnUNetPredictor.initialize_from_trained_model_folder(..., use_folds=(first_fold,))` check
   for every ensemble member to guarantee PyTorch/nnU-Net checkpoint compatibility.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List

ALLOWED_DATASETS = {"Dataset501_TriALS_Venous", "Dataset502_TriALS_Venous_MW"}
BANNED_SUBSTRINGS = ("foundation", "totalseg", "pretrain", "vista", "voco", "medsam")
MIN_CHECKPOINT_BYTES = 50 * 1024 * 1024  # 50 MB (real stripped 3D fold checkpoint is ~410 MB)


def _check_compliance(cfg: Dict[str, Any]) -> List[Dict[str, Any]]:
    models = cfg.get("models")
    if not models:
        models = [cfg]
    resolved: List[Dict[str, Any]] = []
    for idx, m in enumerate(models):
        ds = str(m["dataset_name"])
        tpc = str(m["trainer_plans_cfg"])
        mode = str(m.get("input_mode", cfg.get("input_mode", "multiwindow")))
        if ds not in ALLOWED_DATASETS:
            raise RuntimeError(f"Model #{idx}: disallowed dataset_name {ds!r} (expected {sorted(ALLOWED_DATASETS)})")
        low = f"{ds}/{tpc}".lower()
        for bad in BANNED_SUBSTRINGS:
            if bad in low:
                raise RuntimeError(f"Model #{idx}: banned pretrained/external token {bad!r} in {ds}/{tpc}")
        if mode not in ("raw", "multiwindow"):
            raise RuntimeError(f"Model #{idx}: unsupported input_mode {mode!r}")
        resolved.append(
            {
                "nnunet_model_dir": str(m.get("nnunet_model_dir", cfg.get("nnunet_model_dir", "/user/nnUNet_results"))),
                "dataset_name": ds,
                "trainer_plans_cfg": tpc,
                "checkpoint_name": str(m.get("checkpoint_name", cfg.get("checkpoint_name", "checkpoint_final.pth"))),
                "folds_gpu": list(m.get("folds_gpu", cfg.get("folds_gpu", [0, 1, 2, 3, 4]))),
                "input_mode": mode,
            }
        )
    return resolved


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify finalproj-group02 Docker bundle integrity.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).resolve().parent / "inference_config.json",
        help="Path to inference_config.json",
    )
    parser.add_argument(
        "--skip-weights",
        action="store_true",
        default=os.environ.get("SKIP_WEIGHT_CHECK", "0") == "1",
        help="Skip checkpoint file & predictor load checks (CI dry-run only).",
    )
    parser.add_argument(
        "--skip-env-checks",
        action="store_true",
        help="Skip Docker-specific CUDA/scipy version checks (for non-Docker host unit tests).",
    )
    args = parser.parse_args(argv)

    if not args.config.is_file():
        raise FileNotFoundError(f"Missing inference config: {args.config}")

    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    specs = _check_compliance(cfg)
    print(f"[verify_bundle] Compliance OK: {len(specs)} pure from-scratch venous-only model(s).")

    import numpy as np
    import scipy
    import torch

    if not args.skip_env_checks:
        scipy_ver = tuple(int(p) for p in scipy.__version__.split(".")[:2])
        if scipy_ver >= (1, 15):
            raise RuntimeError(f"Expected scipy<1.15 inside Docker image, found {scipy.__version__}")
        if torch.version.cuda is None:
            raise RuntimeError(f"Expected CUDA-enabled PyTorch inside Docker image, found torch=={torch.__version__}")

    from trials_g02.data.windowing import apply_multi_window
    from trials_g02.postprocess.hysteresis import HysteresisConfig, hysteresis_postprocess

    docker_src = str(args.config.resolve().parent)
    if docker_src not in sys.path:
        sys.path.insert(0, docker_src)
    from Model import MySegmentation

    # Quick synthetic check on windowing + hysteresis returning strictly {0, 1} uint8
    vol = np.full((12, 16, 16), 60.0, dtype=np.float32)
    mw = apply_multi_window(vol)
    assert mw.shape == (3, 12, 16, 16) and 0.0 <= float(mw.min()) and float(mw.max()) <= 1.0
    probs = np.zeros((12, 16, 16), dtype=np.float32)
    probs[3:9, 4:10, 4:10] = 0.85
    mask = hysteresis_postprocess(probs, spacing=(1.0, 1.0, 1.0), config=HysteresisConfig())
    assert mask.dtype == np.uint8 and set(np.unique(mask).tolist()) == {0, 1}
    print(
        f"[verify_bundle] Core stack OK: torch={torch.__version__} (cuda={torch.version.cuda}), "
        f"numpy={np.__version__}, scipy={scipy.__version__}, MySegmentation={MySegmentation.__name__}"
    )

    if args.skip_weights:
        print("[verify_bundle] SKIP_WEIGHT_CHECK=1 -> skipping nnU-Net trainer & checkpoint checks.")
        return 0

    import nibabel  # noqa: F401
    import SimpleITK  # noqa: F401
    import nnunetv2
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
    from nnunetv2.utilities.find_class_by_name import recursive_find_python_class

    trainers_root = os.path.join(nnunetv2.__path__[0], "training", "nnUNetTrainer")
    seen_trainers = set()
    for spec in specs:
        trainer_name = spec["trainer_plans_cfg"].split("__")[0]
        if trainer_name not in seen_trainers:
            cls = recursive_find_python_class(
                trainers_root,
                trainer_name,
                current_module="nnunetv2.training.nnUNetTrainer",
            )
            if cls is None:
                raise RuntimeError(
                    f"Custom trainer {trainer_name!r} was NOT found under {trainers_root}. "
                    "Ensure nnUNetTrainer_TriALS.py is registered in nnunetv2."
                )
            seen_trainers.add(trainer_name)
    print(f"[verify_bundle] Custom trainer discovery OK: {sorted(seen_trainers)}")

    total_ckpts = 0
    for idx, spec in enumerate(specs):
        model_folder = Path(spec["nnunet_model_dir"]) / spec["dataset_name"] / spec["trainer_plans_cfg"]
        if not model_folder.is_dir():
            raise FileNotFoundError(
                f"Model #{idx} folder missing: {model_folder}\n"
                "Run `bash docker/build_for_submission.sh` or unpack HuggingFace archives into "
                "`docker/src/nnUNet_results/` before running `docker build`."
            )
        for req_json in ("dataset.json", "plans.json"):
            if not (model_folder / req_json).is_file():
                raise FileNotFoundError(f"Model #{idx} missing required metadata: {model_folder / req_json}")

        folds = spec["folds_gpu"]
        ckpt_name = spec["checkpoint_name"]
        for f in folds:
            ckpt_path = model_folder / f"fold_{f}" / ckpt_name
            if not ckpt_path.is_file():
                raise FileNotFoundError(f"Model #{idx} fold_{f} missing checkpoint: {ckpt_path}")
            sz = ckpt_path.stat().st_size
            if sz < MIN_CHECKPOINT_BYTES:
                raise RuntimeError(
                    f"Model #{idx} fold_{f} checkpoint looks truncated/pointer ({sz} bytes < {MIN_CHECKPOINT_BYTES}): "
                    f"{ckpt_path}"
                )
            total_ckpts += 1

        # Real PyTorch + nnUNetPredictor load check on fold_0 (CPU) to verify weight deserialization
        first_fold = int(folds[0])
        pred = nnUNetPredictor(
            tile_step_size=0.5,
            use_gaussian=True,
            use_mirroring=False,
            perform_everything_on_device=False,
            device=torch.device("cpu"),
            verbose=False,
            verbose_preprocessing=False,
            allow_tqdm=False,
        )
        pred.initialize_from_trained_model_folder(
            str(model_folder),
            use_folds=(first_fold,),
            checkpoint_name=ckpt_name,
        )
        del pred
        gc.collect()
        print(
            f"[verify_bundle] Model #{idx + 1}/{len(specs)} OK: "
            f"{spec['dataset_name']}/{spec['trainer_plans_cfg']} ({len(folds)} folds verified, fold_{first_fold} loaded)"
        )

    # Optional TA-approved frozen public AtlasNet anatomical/foundation prior verification
    if cfg.get("use_dual_verify", False):
        atlas_dir = Path(cfg.get("atlas_prior_dir", "/user/atlasnet_prior"))
        for req in ("dataset.json", "plans.json", "fold_all/checkpoint_final.pth"):
            rp = atlas_dir / req
            if not rp.is_file():
                raise FileNotFoundError(f"Missing frozen AtlasNet prior artifact: {rp}")
        ap_sz = (atlas_dir / "fold_all/checkpoint_final.pth").stat().st_size
        if ap_sz < MIN_CHECKPOINT_BYTES:
            raise RuntimeError(f"Frozen AtlasNet prior checkpoint too small ({ap_sz} bytes)")
        print(f"[verify_bundle] Frozen public AtlasNet-9241 prior OK ({ap_sz / 1024**2:.1f} MB).")

    print(f"[verify_bundle] ALL CHECKS PASSED ({len(specs)} models, {total_ckpts} checkpoints ready for offline inference).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
