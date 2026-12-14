"""4x-H20 parallel strict Out-Of-Fold (OOF) probability exporter for teammate checkpoints 01-03.

Supports:
  - `std`: exact baseline reproduction (`tile_step_size=0.5`, 8-way mirror TTA, `delta_hu=0`)
  - `hu_minus12` / `hu_plus12`: Physics-aware Contrast/HU-Shift Test-Time Augmentation (+/- 12 HU)
  - `dense_step35`: Dense-overlap sliding-window TTA (`tile_step_size=0.35`)
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from nnunetv2.imageio.simpleitk_reader_writer import SimpleITKIO
from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from trials_g02.data.windowing import DEFAULT_WINDOWS, apply_multi_window


MODEL_SPECS = {
    "01_M5L_mw_500": {
        "dataset_name": "Dataset502_TriALS_Venous_MW",
        "trainer_plans_cfg": "nnUNetTrainer_TriALS_InstVolBlob_500ep__nnUNetResEncUNetLPlans__3d_fullres",
        "input_mode": "multiwindow",
    },
    "02_M5L_raw_500": {
        "dataset_name": "Dataset501_TriALS_Venous",
        "trainer_plans_cfg": "nnUNetTrainer_TriALS_InstVolRaw_500ep__nnUNetResEncUNetLPlans__3d_fullres",
        "input_mode": "raw",
    },
    "03_M3_mw_250": {
        "dataset_name": "Dataset502_TriALS_Venous_MW",
        "trainer_plans_cfg": "nnUNetTrainer_TriALS_InstVolBlob_250ep__nnUNetResEncUNetMPlans__3d_fullres",
        "input_mode": "multiwindow",
    },
}


def prepare_input(image_np: np.ndarray, input_mode: str, delta_hu: float = 0.0) -> np.ndarray:
    vol = image_np[0] if image_np.ndim == 4 else image_np
    vol = vol.astype(np.float32, copy=True)
    if abs(delta_hu) > 1e-6:
        # Apply HU bolus-timing shift strictly to soft-tissue/body range (avoid shifting scanner padding -1024/-2048 HU)
        tissue_mask = (vol > -250.0) & (vol < 600.0)
        vol[tissue_mask] += float(delta_hu)
    if input_mode == "raw":
        return vol[None, ...]
    if input_mode == "multiwindow":
        return apply_multi_window(vol, DEFAULT_WINDOWS)
    raise ValueError(f"Unsupported input_mode: {input_mode}")


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-key", required=True, choices=sorted(MODEL_SPECS.keys()))
    parser.add_argument("--weights-root", type=Path, required=True, help="Root nnUNet_results folder containing unpacked 01-03")
    parser.add_argument("--data-root", type=Path, required=True, help="TriALS Dataset_TriALS folder containing imagesTr/")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output dir for <case_id>.npz OOF foreground probabilities")
    parser.add_argument("--tile-step", type=float, default=0.5)
    parser.add_argument("--delta-hu", type=float, default=0.0, help="Training-free physical HU shift for Contrast TTA")
    parser.add_argument("--worker-id", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=1)
    parser.add_argument("--folds", type=int, nargs="*", default=[0, 1, 2, 3, 4])
    args = parser.parse_args()

    torch.set_num_threads(4)
    device = torch.device("cuda", 0)
    spec = MODEL_SPECS[args.model_key]
    model_folder = args.weights_root / spec["dataset_name"] / spec["trainer_plans_cfg"]
    assert model_folder.is_dir(), f"Missing unpacked model folder: {model_folder}"

    splits = json.loads((REPO_ROOT / "artifacts/splits_5fold.json").read_text(encoding="utf-8"))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    io = SimpleITKIO()

    # Group assigned cases by fold so each fold checkpoint is loaded ONLY ONCE per GPU worker!
    by_fold: dict[int, list[str]] = {}
    all_pairs = []
    for fi in args.folds:
        for cid in splits[fi]["val"]:
            all_pairs.append((fi, cid))
    for idx, (fi, cid) in enumerate(all_pairs):
        if idx % args.num_workers == args.worker_id:
            by_fold.setdefault(fi, []).append(cid)

    total_assigned = sum(len(v) for v in by_fold.values())
    print(
        f"[W{args.worker_id}/{args.num_workers}] {args.model_key} step={args.tile_step} dHU={args.delta_hu:+.0f} "
        f"assigned {total_assigned} OOF cases across folds {sorted(by_fold.keys())}",
        flush=True,
    )

    done = 0
    for fi in sorted(by_fold.keys()):
        pending = [c for c in by_fold[fi] if not (args.out_dir / f"{c}.npz").is_file()]
        if not pending:
            done += len(by_fold[fi])
            continue

        predictor = nnUNetPredictor(
            tile_step_size=float(args.tile_step),
            use_gaussian=True,
            use_mirroring=True,
            perform_everything_on_device=True,
            device=device,
            verbose=False,
            verbose_preprocessing=False,
            allow_tqdm=False,
        )
        predictor.initialize_from_trained_model_folder(
            str(model_folder),
            use_folds=(fi,),
            checkpoint_name="checkpoint_final.pth",
        )

        for cid in pending:
            t0 = time.monotonic()
            img_path = args.data_root / "imagesTr" / cid / f"{cid}_venous.nii.gz"
            image_np, props = io.read_images([str(img_path)])
            model_in = prepare_input(image_np, spec["input_mode"], delta_hu=args.delta_hu)
            _, probs = predictor.predict_single_npy_array(model_in, props, None, None, True)
            fg = np.asarray(probs[1] if probs.ndim == 4 else probs, dtype=np.float16)

            dst = args.out_dir / f"{cid}.npz"
            tmp = args.out_dir / f".{cid}.tmp.{os.getpid()}.npz"
            with open(tmp, "wb") as f_out:
                # Save in exact nnU-Net (Z, Y, X) fp16 format expected by trials_g02.postprocess.calibrate.load_prob_volume!
                np.savez_compressed(f_out, probabilities=fg)
            os.replace(tmp, dst)
            del image_np, model_in, probs, fg
            torch.cuda.empty_cache()
            done += 1
            print(
                f"  [W{args.worker_id} {done:02d}/{total_assigned:02d}] {args.model_key} fold_{fi} {cid} ({time.monotonic()-t0:.1f}s)",
                flush=True,
            )

        del predictor
        gc.collect()
        torch.cuda.empty_cache()

    print(f"[W{args.worker_id}] Finished {args.model_key} (step={args.tile_step}, dHU={args.delta_hu:+.0f}).", flush=True)


if __name__ == "__main__":
    main()
