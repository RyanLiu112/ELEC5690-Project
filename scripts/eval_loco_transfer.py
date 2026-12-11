"""Zero-shot cross-center (Egypt -> China) 3D Hysteresis v2 transfer evaluation for LOCO OOD.

Calibrates HysteresisConfig strictly on the 12 Egypt validation cases from Fold 0
(touching ZERO China labels), transfers that single config zero-shot to the 20 unseen
China scans in `nnUNet_results_loco`, and evaluates with unmodified official `evaluate.py`.
Also supports evaluating a simple average probability ensemble across LOCO models.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
from pathlib import Path
from typing import Any, Dict, List

import nibabel as nib
import numpy as np

from trials_g02.data.audit import infer_center
from trials_g02.eval.diagnostics import run_diagnostics
from trials_g02.eval.official_eval import run_official_eval
from trials_g02.postprocess.calibrate import (
    _aggregate_case_stats,
    _evaluate_one_case_all_configs,
    _rank_candidates,
    build_grid,
    load_prob_volume,
)
from trials_g02.postprocess.hysteresis import HysteresisConfig, hysteresis_postprocess


def main() -> None:
    parser = argparse.ArgumentParser(description="Zero-shot Egypt->China hysteresis transfer for LOCO OOD.")
    parser.add_argument("--source-prob-dir", type=Path, required=True, help="Fold-0 val dir used to fit on Egypt cases only.")
    parser.add_argument("--loco-prob-dir", type=Path, required=True, help="LOCO Egypt->China val dir (20 China .npz).")
    parser.add_argument("--splits-5fold", type=Path, required=True)
    parser.add_argument("--splits-loco", type=Path, required=True)
    parser.add_argument("--gt-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--grid-preset", type=str, default="v2", choices=["v1", "v2", "v3"])
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    s5 = json.loads(args.splits_5fold.read_text(encoding="utf-8"))
    egypt_cal_ids = sorted(c for c in s5[0]["val"] if infer_center(c) == "egypt")
    sloco = json.loads(args.splits_loco.read_text(encoding="utf-8"))
    china_test_ids = sorted(sloco[0]["val"])

    grid = build_grid(preset=args.grid_preset)
    grid_dicts = [cfg.__dict__ for cfg in grid]
    print(f"[LOCO Transfer] Fitting strictly on {len(egypt_cal_ids)} Egypt cases x {len(grid)} configs...", flush=True)

    cache: Dict[str, List[Dict[str, Any]]] = {}
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context("spawn")) as ex:
        futs = [
            ex.submit(_evaluate_one_case_all_configs, cid, args.source_prob_dir, args.gt_dir, grid_dicts)
            for cid in egypt_cal_ids
        ]
        for fut in futs:
            c, st = fut.result()
            cache[c] = st

    cands = [
        {"config": cd, "metrics": _aggregate_case_stats([cache[c][i] for c in egypt_cal_ids])}
        for i, cd in enumerate(grid_dicts)
    ]
    ranked = _rank_candidates(cands)
    best_cfg = HysteresisConfig(**ranked[0]["config"])
    print(f"[LOCO Transfer] Selected Egypt-only config: {best_cfg.__dict__}", flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    pred_dir = args.out_dir / "preds"
    pred_dir.mkdir(exist_ok=True)

    for cid in china_test_ids:
        gt_im = nib.load(str(args.gt_dir / f"{cid}.nii.gz"))
        spacing = tuple(float(z) for z in gt_im.header.get_zooms()[:3])
        p_path = args.loco_prob_dir / f"{cid}.npz"
        if not p_path.exists():
            p_path = args.loco_prob_dir / f"{cid}.nii.gz"
        probs = load_prob_volume(p_path)
        mask = hysteresis_postprocess(probs, spacing=spacing, config=best_cfg, z_axis=2)
        nib.save(nib.Nifti1Image(mask, gt_im.affine, gt_im.header.copy()), str(pred_dir / f"{cid}.nii.gz"))

    metrics = run_official_eval(china_test_ids, pred_dir, args.gt_dir, args.out_dir)
    diag = run_diagnostics(china_test_ids, pred_dir, args.gt_dir, args.out_dir / "diagnostics")
    summary = {
        "egypt_cal_ids": egypt_cal_ids,
        "china_test_ids": china_test_ids,
        "selected_config": best_cfg.__dict__,
        "egypt_cal_metrics": ranked[0]["metrics"],
        "china_loco_official_metrics": metrics,
        "china_loco_diagnostics": diag,
    }
    (args.out_dir / "transfer_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[LOCO Transfer] Official China 20 OOF:", json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
