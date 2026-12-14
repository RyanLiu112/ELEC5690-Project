"""Master Training-Free Enhancement & Ablation Suite built directly on teammate checkpoints 01-03.

Strictly evaluates every Track-1 (zero external weights) and Track-2 (TA-approved frozen open-source
anatomical priors) variant on the EXACT same `artifacts/splits_5fold.json` (80 patients, 183 lesions,
6 empty scans) under leak-free outer 5-fold Nested CV and unmodified official `evaluate.py`,
with paired Wilcoxon signed-rank tests & 2,000-replicate paired bootstrap 95% CIs vs. Champion!
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import nibabel as nib
import numpy as np
from scipy.stats import wilcoxon

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from trials_g02.eval.diagnostics import run_diagnostics
from trials_g02.eval.official_eval import RANKED_METRICS, run_official_eval
from trials_g02.postprocess.calibrate import load_prob_volume, nested_cv_calibrate
from trials_g02.postprocess.training_free import SoftAnatomyConfig, nested_cv_calibrate_v4


def fuse_prob_dirs(
    case_ids: Sequence[str],
    prob_dirs: Sequence[Path],
    weights: Sequence[float],
    fusion: str,
    out_prob_dir: Path,
    temperature: float = 1.0,
    workers: int = 12,
) -> Path:
    """Fuse multiple native probability directories (`arith`, `geom`, `hybrid`, or `logit`) into fp16 .npz."""
    out_prob_dir.mkdir(parents=True, exist_ok=True)
    w_arr = np.asarray(weights, dtype=np.float64)
    w_arr = (w_arr / w_arr.sum()).tolist()

    tasks = [
        (cid, [str(d) for d in prob_dirs], w_arr, fusion, float(temperature), str(out_prob_dir))
        for cid in case_ids
        if not (out_prob_dir / f"{cid}.npz").is_file()
    ]
    if tasks:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            list(pool.map(_fuse_one_worker, tasks))
    return out_prob_dir


def _fuse_one_worker(args) -> str:
    cid, pdirs, weights, fusion, temp, out_dir = args
    arith = None
    log_geom = None
    logit_acc = None

    for d, w in zip(pdirs, weights):
        pf = Path(d) / f"{cid}.npz"
        if not pf.is_file():
            pf = Path(d) / f"{cid}.nii.gz"
        p = load_prob_volume(pf)
        if abs(temp - 1.0) > 1e-4:
            pc = np.clip(p, 1e-5, 1.0 - 1e-5)
            p = 1.0 / (1.0 + np.exp(-np.log(pc / (1.0 - pc)) / temp))
        if fusion in ("arith", "hybrid"):
            arith = (p * w) if arith is None else (arith + p * w)
        if fusion in ("geom", "hybrid"):
            lg = np.log(np.clip(p, 1e-6, 1.0)) * w
            log_geom = lg if log_geom is None else (log_geom + lg)
        if fusion == "logit":
            pc = np.clip(p, 1e-5, 1.0 - 1e-5)
            lt = np.log(pc / (1.0 - pc)) * w
            logit_acc = lt if logit_acc is None else (logit_acc + lt)

    if fusion == "arith":
        fused = arith
    elif fusion == "geom":
        fused = np.exp(log_geom)
    elif fusion == "logit":
        fused = 1.0 / (1.0 + np.exp(-logit_acc))
    else:
        fused = 0.5 * arith + 0.5 * np.exp(log_geom)

    dst = Path(out_dir) / f"{cid}.npz"
    tmp = Path(out_dir) / f".{cid}.tmp.{os.getpid()}.npz"
    with open(tmp, "wb") as f_out:
        np.savez_compressed(f_out, probabilities=np.transpose(fused, (2, 1, 0)).astype(np.float16))
    os.replace(tmp, dst)
    return cid


def paired_stats_vs_ref(ref_csv: Path, cand_csv: Path, n_boot: int = 2000, seed: int = 42) -> Dict[str, Any]:
    with ref_csv.open() as f:
        ref = {r["Image_gt"]: float(r["DSC"]) for r in csv.DictReader(f)}
    with cand_csv.open() as f:
        cand = {r["Image_gt"]: float(r["DSC"]) for r in csv.DictReader(f)}
    keys = sorted(ref.keys())
    a = np.array([ref[k] for k in keys], dtype=np.float64)
    b = np.array([cand[k] for k in keys], dtype=np.float64)
    diff = b - a
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    boot_means = diff[idx].mean(axis=1)
    nz = diff[np.abs(diff) > 1e-12]
    pval = float(wilcoxon(nz).pvalue) if len(nz) > 0 else 1.0
    return {
        "delta_dice_mean": round(float(diff.mean()), 5),
        "ci95_low": round(float(np.percentile(boot_means, 2.5)), 5),
        "ci95_high": round(float(np.percentile(boot_means, 97.5)), 5),
        "wins": int(np.sum(diff > 1e-12)),
        "ties": int(np.sum(np.abs(diff) <= 1e-12)),
        "losses": int(np.sum(diff < -1e-12)),
        "wilcoxon_p": pval,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--oof-root", type=Path, required=True, help="Root containing 01_std, 02_std, 03_std, etc.")
    parser.add_argument("--gt-dir", type=Path, required=True)
    parser.add_argument("--ct-dir", type=Path, required=True, help="Dataset_TriALS/imagesTr")
    parser.add_argument("--priors-root", type=Path, required=True, help="v2/anatomy_priors")
    parser.add_argument("--zeroshot-atlas-dir", type=Path, default=None, help="Optional frozen AtlasNet zero-shot probs")
    parser.add_argument("--out-root", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()

    splits_path = REPO_ROOT / "artifacts/splits_5fold.json"
    splits = json.loads(splits_path.read_text(encoding="utf-8"))
    all_ids = [c for sp in splits for c in sp["val"]]
    args.out_root.mkdir(parents=True, exist_ok=True)

    p01 = args.oof_root / "01_M5L_mw_500_std"
    p02 = args.oof_root / "02_M5L_raw_500_std"
    p03 = args.oof_root / "03_M3_mw_250_std"

    # Build fused probability directories for all candidate training-free combinations
    fused_specs: List[Tuple[str, List[Path], List[float], str]] = [
        ("E0_champ3_arith_std", [p01, p02, p03], [1.0, 1.0, 1.0], "arith"),
        ("E1_champ3_weighted_arith", [p01, p02, p03], [0.35, 0.45, 0.20], "arith"),
        ("E2_champ3_hybrid", [p01, p02, p03], [0.35, 0.45, 0.20], "hybrid"),
        ("E3_champ3_logit", [p01, p02, p03], [0.35, 0.45, 0.20], "logit"),
    ]

    # Add Contrast-TTA & Dense-Step TTA fused probability volumes if exported
    p01_m12 = args.oof_root / "01_M5L_mw_500_hu_m12"
    p01_p12 = args.oof_root / "01_M5L_mw_500_hu_p12"
    p02_m12 = args.oof_root / "02_M5L_raw_500_hu_m12"
    p02_p12 = args.oof_root / "02_M5L_raw_500_hu_p12"
    p01_d35 = args.oof_root / "01_M5L_mw_500_step35"
    p02_d35 = args.oof_root / "02_M5L_raw_500_step35"

    if p01_m12.is_dir() and p01_p12.is_dir() and p02_m12.is_dir() and p02_p12.is_dir():
        p01_ctta = fuse_prob_dirs(all_ids, [p01, p01_m12, p01_p12], [0.5, 0.25, 0.25], "arith", args.out_root / "probs/01_ctta", workers=args.workers)
        p02_ctta = fuse_prob_dirs(all_ids, [p02, p02_m12, p02_p12], [0.5, 0.25, 0.25], "arith", args.out_root / "probs/02_ctta", workers=args.workers)
        fused_specs.append(("E4_champ3_contrast_tta", [p01_ctta, p02_ctta, p03], [1.0, 1.0, 1.0], "arith"))
        fused_specs.append(("E5_champ3_ctta_weighted", [p01_ctta, p02_ctta, p03], [0.35, 0.45, 0.20], "hybrid"))

    if p01_d35.is_dir() and p02_d35.is_dir():
        p01_dens = fuse_prob_dirs(all_ids, [p01, p01_d35], [0.5, 0.5], "arith", args.out_root / "probs/01_dense", workers=args.workers)
        p02_dens = fuse_prob_dirs(all_ids, [p02, p02_d35], [0.5, 0.5], "arith", args.out_root / "probs/02_dense", workers=args.workers)
        fused_specs.append(("E6_champ3_dense_tta", [p01_dens, p02_dens, p03], [1.0, 1.0, 1.0], "arith"))

    if p01_m12.is_dir() and p01_d35.is_dir():
        p01_all = fuse_prob_dirs(all_ids, [p01, p01_d35, p01_m12, p01_p12], [0.35, 0.35, 0.15, 0.15], "arith", args.out_root / "probs/01_full_tta", workers=args.workers)
        p02_all = fuse_prob_dirs(all_ids, [p02, p02_d35, p02_m12, p02_p12], [0.35, 0.35, 0.15, 0.15], "arith", args.out_root / "probs/02_full_tta", workers=args.workers)
        fused_specs.append(("E7_champ3_full_tta", [p01_all, p02_all, p03], [0.35, 0.45, 0.20], "arith"))
        fused_specs.append(("E8_champ3_full_tta_hyb", [p01_all, p02_all, p03], [0.35, 0.45, 0.20], "hybrid"))

    fused_dirs: Dict[str, Path] = {}
    for name, dirs, ws, fmode in fused_specs:
        print(f"=== Fusing {name} ({fmode}, w={ws}) ===", flush=True)
        fused_dirs[name] = fuse_prob_dirs(all_ids, dirs, ws, fmode, args.out_root / "probs" / name, workers=args.workers)

    # Optional: blend frozen zero-shot AtlasNet lesion prior (convert uint8 npz on the fly if needed)
    if args.zeroshot_atlas_dir is not None and args.zeroshot_atlas_dir.is_dir():
        zs_nnunet_dir = args.out_root / "probs/zeroshot_atlas_nnunet_fmt"
        zs_nnunet_dir.mkdir(parents=True, exist_ok=True)
        for cid in all_ids:
            dst = zs_nnunet_dir / f"{cid}.npz"
            if not dst.is_file():
                u8 = np.load(str(args.zeroshot_atlas_dir / f"{cid}.npz"))["prob_u8"]
                p = (u8.astype(np.float32) / 255.0).transpose(2, 1, 0).astype(np.float16)
                np.savez_compressed(dst, probabilities=p)
        fused_dirs["E9_champ3_plus_zs_atlas10"] = fuse_prob_dirs(
            all_ids, [fused_dirs["E0_champ3_arith_std"], zs_nnunet_dir], [0.90, 0.10], "arith",
            args.out_root / "probs/E9_champ3_plus_zs_atlas10", workers=args.workers
        )

    # Define the comprehensive Training-Free ablation experiments (all evaluated via strict Nested 5-Fold CV!)
    anat_none = SoftAnatomyConfig(use_hu_tissue_gate=False, use_organ_exclusion=False, use_soft_liver_gate=False)
    anat_hu = SoftAnatomyConfig(use_hu_tissue_gate=True, use_organ_exclusion=False, use_soft_liver_gate=False)
    anat_excl = SoftAnatomyConfig(use_hu_tissue_gate=True, use_organ_exclusion=True, excl_factor=0.15, use_soft_liver_gate=False)
    anat_soft = SoftAnatomyConfig(use_hu_tissue_gate=True, use_organ_exclusion=True, excl_factor=0.15, use_soft_liver_gate=True, safe_margin_mm=15.0, decay_tau_mm=18.0, floor_weight=0.05)

    experiments: List[Tuple[str, str, str, SoftAnatomyConfig, bool]] = [
        # Baseline exact reproduction using Runze's exact v3 calibrator
        ("TF0_Champion3_HystV3_Repro", "E0_champ3_arith_std", "v3", anat_none, False),
        # Track 1 (Zero external weights): Fusion, TTA, HU Tissue Gate, Empty-Case Gate
        ("TF1_WeightedArith_HystV3", "E1_champ3_weighted_arith", "v3", anat_none, False),
        ("TF2_HybridConsensus_HystV3", "E2_champ3_hybrid", "v3", anat_none, False),
        ("TF3_LogitFusion_HystV3", "E3_champ3_logit", "v3", anat_none, False),
        ("TF4_HUTissueGate_V4NoAnat", "E0_champ3_arith_std", "v4", anat_hu, False),
        # Track 2 (TA-approved frozen open-source anatomical priors): Organ Excl -> Soft Liver -> Spatially-Adaptive Hyst v4
        ("TF5_NegOrganExcl_HystV3", "E0_champ3_arith_std", "v4", anat_excl, False),
        ("TF6_SoftAnatGating_V4", "E0_champ3_arith_std", "v4", anat_soft, True),
        ("TF7_Weighted_SoftAnat_V4", "E1_champ3_weighted_arith", "v4", anat_soft, True),
        ("TF8_Hybrid_SoftAnat_V4", "E2_champ3_hybrid", "v4", anat_soft, True),
    ]

    if "E4_champ3_contrast_tta" in fused_dirs:
        experiments.append(("TF9_ContrastTTA_HystV3", "E4_champ3_contrast_tta", "v3", anat_none, False))
        experiments.append(("TF10_ContrastTTA_SoftAnat_V4", "E4_champ3_contrast_tta", "v4", anat_soft, True))
        experiments.append(("TF11_ContrastTTA_Hyb_SoftAnat_V4", "E5_champ3_ctta_weighted", "v4", anat_soft, True))
    if "E6_champ3_dense_tta" in fused_dirs:
        experiments.append(("TF12_DenseStep35_HystV3", "E6_champ3_dense_tta", "v3", anat_none, False))
        experiments.append(("TF13_DenseStep35_SoftAnat_V4", "E6_champ3_dense_tta", "v4", anat_soft, True))
    if "E7_champ3_full_tta" in fused_dirs:
        experiments.append(("TF14_FullTTA_Arith_SoftAnat_V4", "E7_champ3_full_tta", "v4", anat_soft, True))
        experiments.append(("TF15_FullTTA_Hyb_SoftAnat_V4", "E8_champ3_full_tta_hyb", "v4", anat_soft, True))
    if "E9_champ3_plus_zs_atlas10" in fused_dirs:
        experiments.append(("TF16_PlusZSAtlas10_SoftAnat_V4", "E9_champ3_plus_zs_atlas10", "v4", anat_soft, True))

    master_rows: List[Dict[str, Any]] = []
    ref_per_case_csv: Path | None = None

    for exp_name, fkey, mode, acfg, use_spatial in experiments:
        out_dir = args.out_root / "evals" / exp_name
        print(f"\n>>> Running {exp_name} (prob={fkey}, mode={mode}) ...", flush=True)
        if mode == "v3":
            cal = nested_cv_calibrate(
                splits_path=splits_path,
                prob_dir=fused_dirs[fkey],
                gt_dir=args.gt_dir,
                out_dir=out_dir,
                workers=args.workers,
                grid_preset="v3",
            )
            m = cal["nested_cv_oof_metrics"]
            pred_dir = out_dir / "nested_oof_predictions"
            pc_csv = out_dir / "official_nested_oof/per_case_metrics.csv"
        else:
            cal = nested_cv_calibrate_v4(
                splits_path=splits_path,
                prob_dir=fused_dirs[fkey],
                gt_dir=args.gt_dir,
                out_dir=out_dir,
                anat_cfg=acfg,
                ct_dir=args.ct_dir,
                priors_root=args.priors_root,
                workers=args.workers,
                use_v4_spatial_grid=use_spatial,
            )
            m = cal["nested_cv_oof_metrics"]
            pred_dir = out_dir / "nested_oof_predictions"
            pc_csv = out_dir / "official_nested_oof/per_case_metrics.csv"

        diag = run_diagnostics(all_ids, pred_dir, args.gt_dir, out_dir / "diagnostics")
        if ref_per_case_csv is None:
            ref_per_case_csv = pc_csv
            pstats = {"delta_dice_mean": 0.0, "ci95_low": 0.0, "ci95_high": 0.0, "wins": 0, "ties": 80, "losses": 0, "wilcoxon_p": 1.0}
        else:
            pstats = paired_stats_vs_ref(ref_per_case_csv, pc_csv)

        mean6 = float(np.mean([m[k] for k in RANKED_METRICS]))
        emp_ok = diag.get("empty_cases_perfect", diag.get("empty_scan_summary", {}).get("n_perfect", -1))
        row = {
            "experiment": exp_name,
            "prob_source": fkey,
            "mode": mode,
            **{k: round(float(m[k]), 4) for k in RANKED_METRICS},
            "mean6": round(mean6, 4),
            "empty_perfect": emp_ok,
            **pstats,
        }
        master_rows.append(row)
        print(
            f"[DONE {exp_name:34s}] Dsc={row['lesion_dice_per_case']:.4f} LD={row['lesion_dice']:.4f} "
            f"P.5={row['lesion_precision']:.4f} P0={row['lesion_precision_greater_zero']:.4f} "
            f"R.5={row['lesion_recall']:.4f} R0={row['lesion_recall_greater_zero']:.4f} | "
            f"Mean6={row['mean6']:.4f} | Emp={emp_ok} | dDsc={pstats['delta_dice_mean']:+.4f} (p={pstats['wilcoxon_p']:.4g})",
            flush=True,
        )

    (args.out_root / "training_free_leaderboard.json").write_text(json.dumps(master_rows, indent=2), encoding="utf-8")
    with (args.out_root / "training_free_leaderboard.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(master_rows[0].keys()))
        w.writeheader()
        w.writerows(master_rows)
    print(f"\nSaved complete Training-Free leaderboard to {args.out_root / 'training_free_leaderboard.csv'}", flush=True)


if __name__ == "__main__":
    main()
