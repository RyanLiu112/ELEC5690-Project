"""Evaluate weighted softmax probability ensembles across multiple trained nnU-Net v2 models.

Supports combining complementary representations / architectures / losses (e.g., raw HU CT
ResEnc-M + multi-window OOD-aug ResEnc-M/L) using unmodified official `evaluate.py`, plus
optional leak-free Nested-CV 3D Hysteresis calibration on the ensembled probabilities.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List

import nibabel as nib
import numpy as np

from trials_g02.eval.diagnostics import run_diagnostics
from trials_g02.eval.official_eval import run_official_eval
from trials_g02.postprocess.calibrate import load_prob_volume, nested_cv_calibrate


def main() -> None:
    parser = argparse.ArgumentParser(description="Weighted foreground probability ensemble evaluator.")
    parser.add_argument("--prob-dirs", type=Path, nargs="+", required=True, help="Directories containing <case_id>.npz")
    parser.add_argument("--weights", type=float, nargs="*", default=None, help="Optional weights (auto-normalized).")
    parser.add_argument(
        "--fusion",
        type=str,
        default="arith",
        choices=["arith", "geom", "hybrid"],
        help="Probability fusion rule: arithmetic mean, weighted geometric mean, or 0.5*arith + 0.5*geom hybrid.",
    )
    parser.add_argument("--splits-json", type=Path, required=True)
    parser.add_argument("--fold", type=int, default=None, help="Evaluate single fold (omit for all 80 OOF cases).")
    parser.add_argument("--gt-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--calibrate", action="store_true", help="Also run leak-free Nested-CV 3D hysteresis.")
    parser.add_argument("--grid-preset", type=str, default="v2", choices=["v1", "v2", "v2_rich", "v3"])
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--save-probs", action="store_true", help="Persist fused foreground .npz maps.")
    args = parser.parse_args()

    n_models = len(args.prob_dirs)
    weights: List[float] = args.weights if args.weights else [1.0] * n_models
    if len(weights) != n_models:
        raise ValueError(f"Expected {n_models} weights, got {len(weights)}")
    w_sum = sum(weights)
    weights = [w / w_sum for w in weights]

    splits = json.loads(args.splits_json.read_text(encoding="utf-8"))
    case_ids = splits[args.fold]["val"] if args.fold is not None else [c for s in splits for c in s["val"]]

    pred_dir = args.out_dir / "preds_argmax"
    prob_out = args.out_dir / "probs_fused"
    pred_dir.mkdir(parents=True, exist_ok=True)
    if args.save_probs or args.calibrate:
        prob_out.mkdir(parents=True, exist_ok=True)

    for idx, cid in enumerate(case_ids, start=1):
        gt_img = nib.load(str(args.gt_dir / f"{cid}.nii.gz"))
        arith = None
        log_geom = None
        for d, w in zip(args.prob_dirs, weights):
            p_file = d / f"{cid}.npz"
            if not p_file.exists():
                p_file = d / f"{cid}.nii.gz"
            p = load_prob_volume(p_file)
            if args.fusion in ("arith", "hybrid"):
                arith = (p * w) if arith is None else (arith + p * w)
            if args.fusion in ("geom", "hybrid"):
                lp = np.log(np.clip(p, 1e-6, 1.0)) * w
                log_geom = lp if log_geom is None else (log_geom + lp)
        if args.fusion == "arith":
            fused = arith
        elif args.fusion == "geom":
            fused = np.exp(log_geom)
        else:
            fused = 0.5 * arith + 0.5 * np.exp(log_geom)
        assert fused is not None
        mask = (fused >= 0.5).astype(np.uint8)
        nib.save(nib.Nifti1Image(mask, gt_img.affine, gt_img.header.copy()), str(pred_dir / f"{cid}.nii.gz"))
        if args.save_probs or args.calibrate:
            # Save compact fp16 in nnU-Net (Z, Y, X) layout so load_prob_volume reads seamlessly
            np.savez_compressed(
                str(prob_out / f"{cid}.npz"),
                probabilities=np.transpose(fused, (2, 1, 0)).astype(np.float16),
            )
        if idx % 10 == 0 or idx == len(case_ids):
            print(f"[Ensemble] Fused {idx}/{len(case_ids)} cases", flush=True)

    meta = {
        "prob_dirs": [str(p) for p in args.prob_dirs],
        "weights": weights,
        "fusion": args.fusion,
        "fold": args.fold,
        "n_cases": len(case_ids),
    }
    (args.out_dir / "ensemble_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    metrics = run_official_eval(case_ids, pred_dir, args.gt_dir, args.out_dir / "official_argmax")
    diag = run_diagnostics(case_ids, pred_dir, args.gt_dir, args.out_dir / "diagnostics_argmax")
    print("[Ensemble argmax official 6 metrics]", json.dumps(metrics, indent=2), flush=True)
    print("[Ensemble argmax diagnostics]", json.dumps(diag, indent=2), flush=True)

    if args.calibrate:
        cal_dir = args.out_dir / (f"calibrated_{args.grid_preset}" if args.grid_preset != "v1" else "calibrated")
        cal = nested_cv_calibrate(
            splits_path=args.splits_json,
            prob_dir=prob_out,
            gt_dir=args.gt_dir,
            out_dir=cal_dir,
            workers=args.workers,
            single_fold=args.fold,
            grid_preset=args.grid_preset,
        )
        run_diagnostics(
            case_ids,
            cal_dir / "nested_oof_predictions",
            args.gt_dir,
            args.out_dir / f"diagnostics_calibrated_{args.grid_preset}",
        )
        print(f"[Ensemble calibrated ({args.grid_preset}) nested OOF]", json.dumps(cal["nested_cv_oof_metrics"], indent=2), flush=True)


if __name__ == "__main__":
    main()
