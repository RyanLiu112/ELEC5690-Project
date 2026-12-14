"""Full 80-case Training-Free Championship Suite on teammate checkpoints 01-03.

Executes Track 1 (zero external weights) and Track 2 (TA-approved frozen public 1mm AtlasNet anatomy +
conditional intra-hepatic zero-shot foundation calibration + 104-organ exclusion + Spatially-Adaptive
Hysteresis v4) under strict leak-free outer 5-fold Nested CV, followed by PARALLEL verification of
EVERY single experiment through the UNMODIFIED official `vendor/trials_eval/evaluate.py` + paired
Wilcoxon signed-rank tests + center/size-stratified diagnostics!
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import csv
from dataclasses import asdict
import json
import os
from pathlib import Path
import sys
from typing import Any, Dict, List, Sequence, Tuple

import nibabel as nib
import numpy as np
from scipy.stats import wilcoxon

REPO = Path(__file__).resolve().parents[1]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

from trials_g02.eval.diagnostics import run_diagnostics
from trials_g02.eval.official_eval import RANKED_METRICS, run_official_eval
from trials_g02.postprocess.calibrate import load_prob_volume, nested_cv_calibrate
from trials_g02.postprocess.training_free import SoftAnatomyConfig, nested_cv_calibrate_v4


def _fuse_worker(args) -> str:
    cid, pdirs, weights, mode, lam, out_dir = args
    arrs = []
    for d in pdirs:
        pf = Path(d) / f"{cid}.npz"
        arrs.append(load_prob_volume(pf))

    w = np.asarray(weights, dtype=np.float32)
    w = w / w.sum()

    arith = np.zeros_like(arrs[0], dtype=np.float32)
    for a, wi in zip(arrs, w):
        arith += wi * a

    if mode == "arith":
        fused = arith
    elif mode == "hybrid":
        log_g = np.zeros_like(arith, dtype=np.float32)
        for a, wi in zip(arrs, w):
            log_g += wi * np.log(np.clip(a, 1e-6, 1.0))
        fused = 0.5 * arith + 0.5 * np.exp(log_g)
    elif mode == "logit":
        lacc = np.zeros_like(arith, dtype=np.float32)
        for a, wi in zip(arrs, w):
            ac = np.clip(a, 1e-5, 1.0 - 1e-5)
            lacc += wi * np.log(ac / (1.0 - ac))
        fused = 1.0 / (1.0 + np.exp(-lacc))
    elif mode == "std_gated":
        # Training-free consensus disagreement suppression: penalizes single-model hallucinations!
        var = np.zeros_like(arith, dtype=np.float32)
        for a, wi in zip(arrs, w):
            diff = a - arith
            var += wi * (diff * diff)
        std = np.sqrt(np.maximum(var, 0.0))
        fused = np.clip(arith * np.exp(-float(lam) * std), 0.0, 1.0)
    elif mode == "hybrid_std":
        log_g = np.zeros_like(arith, dtype=np.float32)
        var = np.zeros_like(arith, dtype=np.float32)
        for a, wi in zip(arrs, w):
            log_g += wi * np.log(np.clip(a, 1e-6, 1.0))
            diff = a - arith
            var += wi * (diff * diff)
        std = np.sqrt(np.maximum(var, 0.0))
        hyb = 0.5 * arith + 0.5 * np.exp(log_g)
        fused = np.clip(hyb * np.exp(-float(lam) * std), 0.0, 1.0)
    else:
        raise ValueError(f"Unknown fusion mode: {mode}")

    dst = Path(out_dir) / f"{cid}.npz"
    tmp = Path(out_dir) / f".{cid}.tmp.{os.getpid()}.npz"
    with open(tmp, "wb") as fout:
        np.savez_compressed(fout, probabilities=np.transpose(fused, (2, 1, 0)).astype(np.float16))
    os.replace(tmp, dst)
    return cid


def build_fused(case_ids: Sequence[str], dirs: Sequence[Path], weights: Sequence[float], mode: str, out_dir: Path, lam: float = 0.0, workers: int = 16) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    tasks = [
        (c, [str(d) for d in dirs], list(weights), mode, lam, str(out_dir))
        for c in case_ids
        if not (out_dir / f"{c}.npz").is_file()
    ]
    if tasks:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            list(ex.map(_fuse_worker, tasks))
    return out_dir


def paired_wilcoxon_and_boot(ref_csv: Path, cand_csv: Path, n_boot: int = 2000, seed: int = 42) -> Dict[str, Any]:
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
    bm = diff[idx].mean(axis=1)
    nz = diff[np.abs(diff) > 1e-12]
    pval = float(wilcoxon(nz).pvalue) if len(nz) > 0 else 1.0
    return {
        "delta_dice": round(float(diff.mean()), 4),
        "ci95_lo": round(float(np.percentile(bm, 2.5)), 4),
        "ci95_hi": round(float(np.percentile(bm, 97.5)), 4),
        "wins": int(np.sum(diff > 1e-12)),
        "ties": int(np.sum(np.abs(diff) <= 1e-12)),
        "losses": int(np.sum(diff < -1e-12)),
        "wilcoxon_p": pval,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--oof-root", type=Path, required=True)
    parser.add_argument("--gt-dir", type=Path, required=True)
    parser.add_argument("--ct-dir", type=Path, required=True)
    parser.add_argument("--priors-root", type=Path, required=True)
    parser.add_argument("--zs-atlas-dir", type=Path, required=True)
    parser.add_argument("--out-root", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--include-tta", action="store_true", help="Include Contrast-TTA & Dense-Step variants if 80/80 present")
    args = parser.parse_args()

    splits_path = REPO / "artifacts/splits_5fold.json"
    splits = json.loads(splits_path.read_text(encoding="utf-8"))
    all_ids = [c for s in splits for c in s["val"]]
    args.out_root.mkdir(parents=True, exist_ok=True)

    p01 = args.oof_root / "01_M5L_mw_500_std"
    p02 = args.oof_root / "02_M5L_raw_500_std"
    p03 = args.oof_root / "03_M3_mw_250_std"
    for p in (p01, p02, p03):
        n = len(list(p.glob("*.npz")))
        assert n == 80, f"Expected 80 OOF probs in {p}, found {n}"

    # 1) Build fused probability maps
    print("=== [Phase 1] Building fused probability volumes ===", flush=True)
    fdirs: Dict[str, Path] = {}
    fuse_jobs = [
        ("F0_equal_arith", [p01, p02, p03], [1.0, 1.0, 1.0], "arith", 0.0),
        ("F1_weighted_arith", [p01, p02, p03], [0.35, 0.45, 0.20], "arith", 0.0),
        ("F2_equal_hybrid", [p01, p02, p03], [1.0, 1.0, 1.0], "hybrid", 0.0),
        ("F3_weighted_hybrid", [p01, p02, p03], [0.35, 0.45, 0.20], "hybrid", 0.0),
        ("F4_std_gated_10", [p01, p02, p03], [0.35, 0.45, 0.20], "std_gated", 1.0),
        ("F5_weighted_logit", [p01, p02, p03], [0.35, 0.45, 0.20], "logit", 0.0),
    ]
    if args.include_tta:
        p01_m = args.oof_root / "01_M5L_mw_500_hu_m12"
        p01_p = args.oof_root / "01_M5L_mw_500_hu_p12"
        p02_m = args.oof_root / "02_M5L_raw_500_hu_m12"
        p02_p = args.oof_root / "02_M5L_raw_500_hu_p12"
        if all(len(list(x.glob("*.npz"))) == 80 for x in (p01_m, p01_p, p02_m, p02_p)):
            p01_c = build_fused(all_ids, [p01, p01_m, p01_p], [0.5, 0.25, 0.25], "arith", args.out_root / "probs/01_ctta", workers=args.workers)
            p02_c = build_fused(all_ids, [p02, p02_m, p02_p], [0.5, 0.25, 0.25], "arith", args.out_root / "probs/02_ctta", workers=args.workers)
            fuse_jobs.append(("F6_ctta_arith", [p01_c, p02_c, p03], [1.0, 1.0, 1.0], "arith", 0.0))
            fuse_jobs.append(("F7_ctta_w_hybrid", [p01_c, p02_c, p03], [0.35, 0.45, 0.20], "hybrid", 0.0))

    for name, dirs, ws, mode, lam in fuse_jobs:
        fdirs[name] = build_fused(all_ids, dirs, ws, mode, args.out_root / "probs" / name, lam=lam, workers=args.workers)
        print(f"  [Fused] {name} ready.", flush=True)

    # 2) Define comprehensive Track-1 & Track-2 Training-Free experiments
    a_none = SoftAnatomyConfig()
    a_hu = SoftAnatomyConfig(use_hu_tissue_gate=True)
    a_excl = SoftAnatomyConfig(use_hu_tissue_gate=True, use_organ_exclusion=True, excl_factor=0.15, use_soft_liver_gate=False)
    a_soft = SoftAnatomyConfig(
        use_hu_tissue_gate=True, use_organ_exclusion=True, excl_factor=0.15,
        use_soft_liver_gate=True, safe_margin_mm=15.0, decay_tau_mm=18.0, floor_weight=0.05,
    )
    a_zs10 = SoftAnatomyConfig(
        use_hu_tissue_gate=True, use_organ_exclusion=True, excl_factor=0.15,
        use_soft_liver_gate=True, safe_margin_mm=15.0, decay_tau_mm=18.0, floor_weight=0.05,
        zs_atlas_alpha=0.10, zs_liver_margin_mm=6.0, zs_blend_mode="arith",
    )
    a_zs15 = SoftAnatomyConfig(
        use_hu_tissue_gate=True, use_organ_exclusion=True, excl_factor=0.15,
        use_soft_liver_gate=True, safe_margin_mm=15.0, decay_tau_mm=18.0, floor_weight=0.05,
        zs_atlas_alpha=0.15, zs_liver_margin_mm=6.0, zs_blend_mode="arith",
    )
    a_zs20 = SoftAnatomyConfig(
        use_hu_tissue_gate=True, use_organ_exclusion=True, excl_factor=0.15,
        use_soft_liver_gate=True, safe_margin_mm=15.0, decay_tau_mm=18.0, floor_weight=0.05,
        zs_atlas_alpha=0.20, zs_liver_margin_mm=6.0, zs_blend_mode="arith",
    )
    a_zs15_boost = SoftAnatomyConfig(
        use_hu_tissue_gate=True, use_organ_exclusion=True, excl_factor=0.15,
        use_soft_liver_gate=True, safe_margin_mm=15.0, decay_tau_mm=18.0, floor_weight=0.05,
        zs_atlas_alpha=0.15, zs_liver_margin_mm=6.0, zs_blend_mode="boost_recall",
    )

    exp_list: List[Tuple[str, str, str, SoftAnatomyConfig, bool]] = [
        # Reference exact reproduction of Runze's Champion 3-model ensemble + Hyst v3
        ("TF0_Base_Champ3_HystV3", "F0_equal_arith", "v3", a_none, False),
        # --- TRACK 1: 100% Zero External Weights ---
        ("TF1_PureHU_Gate_V4", "F0_equal_arith", "v4", a_hu, False),
        ("TF2_WeightedArith_HU_V4", "F1_weighted_arith", "v4", a_hu, False),
        ("TF3_EqualHybrid_HU_V4", "F2_equal_hybrid", "v4", a_hu, False),
        ("TF4_WeightedHybrid_HU_V4", "F3_weighted_hybrid", "v4", a_hu, False),
        ("TF5_StdGated_HU_V4", "F4_std_gated_10", "v4", a_hu, False),
        ("TF6_LogitFusion_HU_V4", "F5_weighted_logit", "v4", a_hu, False),
        # --- TRACK 2: TA-Approved Frozen Open-Source Anatomical + Zero-Shot Foundation Priors ---
        ("TF7_NegOrganExcl_V4", "F0_equal_arith", "v4", a_excl, False),
        ("TF8_SoftAnat_SpatialV4", "F0_equal_arith", "v4", a_soft, True),
        ("TF9_WeightedHyb_SoftAnat_V4", "F3_weighted_hybrid", "v4", a_soft, True),
        ("TF10_IntraZS10_SoftAnat_V4", "F0_equal_arith", "v4", a_zs10, True),
        ("TF11_IntraZS15_SoftAnat_V4", "F0_equal_arith", "v4", a_zs15, True),
        ("TF12_IntraZS20_SoftAnat_V4", "F0_equal_arith", "v4", a_zs20, True),
        ("TF13_WArith_IntraZS15_V4", "F1_weighted_arith", "v4", a_zs15, True),
        ("TF14_WHyb_IntraZS15_V4", "F3_weighted_hybrid", "v4", a_zs15, True),
        ("TF15_WHyb_BoostZS15_V4", "F3_weighted_hybrid", "v4", a_zs15_boost, True),
        ("TF16_StdGated_IntraZS15_V4", "F4_std_gated_10", "v4", a_zs15, True),
    ]
    if "F6_ctta_arith" in fdirs:
        exp_list.append(("TF17_ContrastTTA_HU_V4", "F6_ctta_arith", "v4", a_hu, False))
        exp_list.append(("TF18_ContrastTTA_IntraZS15_V4", "F7_ctta_w_hybrid", "v4", a_zs15, True))

    # 3) Run fast exact Nested-CV & decode all 80 OOF NIfTI masks for every experiment FIRST
    print(f"\n=== [Phase 2] Running exact leak-free 5-fold Nested-CV decoding for {len(exp_list)} experiments ===", flush=True)
    decoded_jobs: List[Tuple[str, str, Path, Path]] = []
    for name, fkey, mode, acfg, use_sp in exp_list:
        out_dir = args.out_root / "evals" / name
        cal_json = out_dir / "calibration_summary.json"
        if mode == "v3":
            # Use v4 with exact v3 reference grid (or run Runze's exact nested_cv_calibrate)
            # We run Runze's exact nested_cv_calibrate directly for TF0!
            if not (out_dir / "nested_oof_predictions").is_dir() or len(list((out_dir / "nested_oof_predictions").glob("*.nii.gz"))) < 80:
                cal = nested_cv_calibrate(splits_path, fdirs[fkey], args.gt_dir, out_dir, workers=args.workers, grid_preset="v3")
                m = cal["nested_cv_oof_metrics"]
                print(f"  [FastExact/Official {name:30s}] Mean6={np.mean([m[k] for k in RANKED_METRICS]):.4f}", flush=True)
            decoded_jobs.append((name, fkey, out_dir / "nested_oof_predictions", out_dir / "official_verified"))
        else:
            cal = nested_cv_calibrate_v4(
                splits_path=splits_path,
                prob_dir=fdirs[fkey],
                gt_dir=args.gt_dir,
                out_dir=out_dir,
                anat_cfg=acfg,
                ct_dir=args.ct_dir,
                priors_root=args.priors_root,
                zs_dir=args.zs_atlas_dir,
                workers=args.workers,
                use_v4_spatial_grid=use_sp,
                run_official_subprocess=False,  # Parallelized across all experiments in Phase 3!
            )
            fm = cal["fast_exact_oof_metrics"]
            fm6 = float(np.mean([fm[k] for k in RANKED_METRICS]))
            print(
                f"  [FastExact {name:30s}] Dsc={fm['lesion_dice_per_case']:.4f} LD={fm['lesion_dice']:.4f} "
                f"P.5={fm['lesion_precision']:.4f} P0={fm['lesion_precision_greater_zero']:.4f} "
                f"R.5={fm['lesion_recall']:.4f} R0={fm['lesion_recall_greater_zero']:.4f} | Mean6={fm6:.4f}",
                flush=True,
            )
            decoded_jobs.append((name, fkey, out_dir / "nested_oof_predictions", out_dir / "official_verified"))

    # 4) Run UNMODIFIED official `evaluate.py` across ALL experiments IN PARALLEL!
    print(f"\n=== [Phase 3] Launching {len(decoded_jobs)} PARALLEL unmodified official evaluate.py runs ===", flush=True)

    def _run_off(job):
        name, fkey, pred_dir, off_dir = job
        if (off_dir / "ranked_6_metrics.json").is_file() and (off_dir / "per_case_metrics.csv").is_file():
            m = json.loads((off_dir / "ranked_6_metrics.json").read_text())
        else:
            m = run_official_eval(all_ids, pred_dir, args.gt_dir, off_dir)
        diag = run_diagnostics(all_ids, pred_dir, args.gt_dir, off_dir.parent / "diagnostics")
        return name, fkey, m, diag, off_dir / "per_case_metrics.csv"

    results_map: Dict[str, Tuple[str, Dict[str, float], Dict[str, Any], Path]] = {}
    with ThreadPoolExecutor(max_workers=min(16, len(decoded_jobs))) as tp:
        for name, fkey, m, diag, pc_csv in tp.map(_run_off, decoded_jobs):
            results_map[name] = (fkey, m, diag, pc_csv)
            m6 = float(np.mean([m[k] for k in RANKED_METRICS]))
            print(f"  [OFFICIAL VERIFIED {name:30s}] Dsc={m['lesion_dice_per_case']:.4f} P.5={m['lesion_precision']:.4f} R.5={m['lesion_recall']:.4f} | Mean6={m6:.4f}", flush=True)

    # 5) Compile master verified leaderboard with paired Wilcoxon p-values & empty-scan counts vs TF0
    ref_csv = results_map["TF0_Base_Champ3_HystV3"][3]
    rows: List[Dict[str, Any]] = []
    print("\n" + "=" * 120, flush=True)
    print(f"{'Experiment':32s} | {'Dsc':>6s} {'LD':>6s} {'P.5':>6s} {'P0':>6s} {'R.5':>6s} {'R0':>6s} | {'Mean6':>6s} | {'Emp':>4s} | {'dDsc':>7s} {'p-val':>8s}", flush=True)
    print("-" * 120, flush=True)
    for name, *_ in exp_list:
        fkey, m, diag, pc_csv = results_map[name]
        m6 = float(np.mean([m[k] for k in RANKED_METRICS]))
        emp = diag.get("empty_cases_perfect", diag.get("empty_scan_summary", {}).get("n_perfect", -1))
        ps = (
            {"delta_dice": 0.0, "ci95_lo": 0.0, "ci95_hi": 0.0, "wins": 0, "ties": 80, "losses": 0, "wilcoxon_p": 1.0}
            if name == "TF0_Base_Champ3_HystV3"
            else paired_wilcoxon_and_boot(ref_csv, pc_csv)
        )
        row = {
            "experiment": name,
            "prob_source": fkey,
            **{k: round(float(m[k]), 4) for k in RANKED_METRICS},
            "mean6": round(m6, 4),
            "empty_perfect": emp,
            **ps,
        }
        rows.append(row)
        print(
            f"{name:32s} | {row['lesion_dice_per_case']:.4f} {row['lesion_dice']:.4f} "
            f"{row['lesion_precision']:.4f} {row['lesion_precision_greater_zero']:.4f} "
            f"{row['lesion_recall']:.4f} {row['lesion_recall_greater_zero']:.4f} | "
            f"{row['mean6']:.4f} | {str(emp):>4s} | {ps['delta_dice']:+7.4f} {ps['wilcoxon_p']:8.2g}",
            flush=True,
        )

    (args.out_root / "champion_tf_leaderboard.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    with (args.out_root / "champion_tf_leaderboard.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\nSaved verified leaderboard -> {args.out_root / 'champion_tf_leaderboard.csv'}", flush=True)


if __name__ == "__main__":
    main()
