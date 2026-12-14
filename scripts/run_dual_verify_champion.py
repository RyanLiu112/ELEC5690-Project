"""Run complete Dual-Paradigm Cross-Verification (v5) Training-Free ablation + parallel official evaluate.py."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path
import sys

import numpy as np
from scipy.stats import wilcoxon

REPO = Path("/m2v_intern_v3/yeyuxiao/verl-omni-1130h3/codex/1212在润泽ckpt基础上继续构建/ELEC5690-Project")
sys.path.insert(0, str(REPO / "src"))

from trials_g02.eval.diagnostics import run_diagnostics
from trials_g02.eval.official_eval import RANKED_METRICS, run_official_eval
from trials_g02.postprocess.dual_verify import nested_cv_calibrate_v5

WORK = Path("/m2v_intern_v3/yeyuxiao/verl-omni-1130h3/codex/1212在润泽ckpt基础上继续构建")
V2 = Path("/m2v_intern_v3/yeyuxiao/verl-omni-1130h3/codex/1210悉尼做xiaomeng项目/v2")
CT_DIR = Path("/m2v_intern_v3/yeyuxiao/verl-omni-1130h3/codex/1210悉尼做xiaomeng项目/data/TriALS-Seg/Dataset_TriALS/imagesTr")
GT_DIR = V2 / "splits/references"
LIVER_DIR = V2 / "anatomy_priors/atlas_1mm_liver"
FM_DIR = V2 / "oof_probs/zeroshot_atlasnet_raw"
SPLITS = REPO / "artifacts/splits_5fold.json"
PROBS_ROOT = WORK / "tf_champion_80/probs"
OUT_ROOT = WORK / "tf_v5_dual_verify"


def paired_stats(ref_csv: Path, cand_csv: Path) -> dict:
    ref = {r["Image_gt"]: float(r["DSC"]) for r in csv.DictReader(ref_csv.open())}
    cand = {r["Image_gt"]: float(r["DSC"]) for r in csv.DictReader(cand_csv.open())}
    keys = sorted(ref.keys())
    a = np.array([ref[k] for k in keys], dtype=np.float64)
    b = np.array([cand[k] for k in keys], dtype=np.float64)
    diff = b - a
    rng = np.random.default_rng(42)
    idx = rng.integers(0, len(diff), size=(2000, len(diff)))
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
    splits = json.loads(SPLITS.read_text())
    all_ids = [c for s in splits for c in s["val"]]
    OUT_ROOT.mkdir(parents=True, exist_ok=True)

    runs = [
        # Track 1 (Zero external weights)
        ("V5_T1_Equal_HU_rank", "F0_equal_arith", "hu_only", "mean_rank"),
        ("V5_T1_Weighted_HU_rank", "F1_weighted_arith", "hu_only", "mean_rank"),
        ("V5_T1_Weighted_HU_m6", "F1_weighted_arith", "hu_only", "mean6"),
        # Track 2a: 1mm Liver Overlap Specificity Gate ONLY (no FM probabilities yet)
        ("V5_T2_Equal_LiverGate_rank", "F0_equal_arith", "liver_only", "mean_rank"),
        ("V5_T2_Weighted_LiverGate_m6", "F1_weighted_arith", "liver_only", "mean6"),
        # Track 2b: FULL Dual-Paradigm Cross-Verification (Specialist x Frozen 9241-scan AtlasNet!)
        ("V5_T2_Equal_DualVerify_rank", "F0_equal_arith", "full", "mean_rank"),
        ("V5_T2_Equal_DualVerify_m6", "F0_equal_arith", "full", "mean6"),
        ("V5_T2_Weighted_DualVerify_rank", "F1_weighted_arith", "full", "mean_rank"),
        ("V5_T2_Weighted_DualVerify_m6", "F1_weighted_arith", "full", "mean6"),
        ("V5_T2_Hybrid_DualVerify_m6", "F3_weighted_hybrid", "full", "mean6"),
    ]

    # Step 1: Fast exact Nested-CV decoding (~25s per run!)
    decoded = []
    for name, fkey, mode, sel in runs:
        od = OUT_ROOT / name
        s = nested_cv_calibrate_v5(
            SPLITS, PROBS_ROOT / fkey, GT_DIR, CT_DIR, LIVER_DIR, FM_DIR, od,
            mode=mode, workers=16, select_by=sel, run_official=False,
        )
        m = s["fast_exact_oof"]
        print(
            f"[FAST {name:32s}] Dsc={m['lesion_dice_per_case']:.4f} LD={m['lesion_dice']:.4f} "
            f"P.5={m['lesion_precision']:.4f} P0={m['lesion_precision_greater_zero']:.4f} "
            f"R.5={m['lesion_recall']:.4f} R0={m['lesion_recall_greater_zero']:.4f} | "
            f"Mean6={s['mean6']:.4f} | Emp={s['empty_perfect']}/6",
            flush=True,
        )
        decoded.append((name, fkey, mode, sel, od / "nested_oof_predictions", od / "official_verified"))

    # Step 2: Parallel UNMODIFIED official evaluate.py across ALL 10 runs simultaneously!
    print(f"\n=== Launching {len(decoded)} PARALLEL unmodified official evaluate.py runs ===", flush=True)

    def _off(item):
        name, fkey, mode, sel, pdir, odir = item
        m = run_official_eval(all_ids, pdir, GT_DIR, odir)
        diag = run_diagnostics(all_ids, pdir, GT_DIR, odir.parent / "diagnostics")
        return name, fkey, mode, sel, m, diag, odir / "per_case_metrics.csv"

    ref_csv = WORK / "tf_champion_80/evals/TF0_Base_Champ3_HystV3/nested_oof_official_metrics/per_case_metrics.csv"
    final_rows = []
    with ThreadPoolExecutor(max_workers=len(decoded)) as tp:
        for name, fkey, mode, sel, m, diag, pc_csv in tp.map(_off, decoded):
            m6 = float(np.mean([m[k] for k in RANKED_METRICS]))
            ps = paired_stats(ref_csv, pc_csv)
            emp = diag.get("empty_cases_perfect", diag.get("empty_scan_summary", {}).get("n_perfect", -1))
            row = {
                "experiment": name, "prob_source": fkey, "mode": mode, "select_by": sel,
                **{k: round(float(m[k]), 4) for k in RANKED_METRICS},
                "mean6": round(m6, 4), "empty_perfect": emp, **ps,
            }
            final_rows.append(row)
            print(
                f"[OFFICIAL {name:32s}] Dsc={row['lesion_dice_per_case']:.4f} LD={row['lesion_dice']:.4f} "
                f"P.5={row['lesion_precision']:.4f} P0={row['lesion_precision_greater_zero']:.4f} "
                f"R.5={row['lesion_recall']:.4f} R0={row['lesion_recall_greater_zero']:.4f} | "
                f"Mean6={row['mean6']:.4f} | Emp={emp} | dDsc={ps['delta_dice']:+.4f} (p={ps['wilcoxon_p']:.3g})",
                flush=True,
            )

    (OUT_ROOT / "v5_official_leaderboard.json").write_text(json.dumps(final_rows, indent=2), encoding="utf-8")
    with (OUT_ROOT / "v5_official_leaderboard.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(final_rows[0].keys()))
        w.writeheader()
        w.writerows(final_rows)
    print(f"=== SAVED {OUT_ROOT / 'v5_official_leaderboard.csv'} ===", flush=True)


if __name__ == "__main__":
    main()
