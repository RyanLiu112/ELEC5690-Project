"""Run Contrast-TTA (+/-12 HU on 01_M5L_mw_500) + Fine-Grained V5 Dual-Paradigm ablation + Full Stratified Diagnostics."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import csv
from dataclasses import asdict
import json
import os
from pathlib import Path
import sys

import nibabel as nib
import numpy as np
from scipy.stats import wilcoxon

REPO = Path("/m2v_intern_v3/yeyuxiao/verl-omni-1130h3/codex/1212在润泽ckpt基础上继续构建/ELEC5690-Project")
sys.path.insert(0, str(REPO / "src"))

from trials_g02.eval.diagnostics import run_diagnostics
from trials_g02.eval.official_eval import RANKED_METRICS, run_official_eval
from trials_g02.postprocess.calibrate import load_prob_volume, nested_cv_calibrate
from trials_g02.postprocess.dual_verify import DualVerifyConfig, nested_cv_calibrate_v5

WORK = Path("/m2v_intern_v3/yeyuxiao/verl-omni-1130h3/codex/1212在润泽ckpt基础上继续构建")
V2 = Path("/m2v_intern_v3/yeyuxiao/verl-omni-1130h3/codex/1210悉尼做xiaomeng项目/v2")
CT_DIR = Path("/m2v_intern_v3/yeyuxiao/verl-omni-1130h3/codex/1210悉尼做xiaomeng项目/data/TriALS-Seg/Dataset_TriALS/imagesTr")
GT_DIR = V2 / "splits/references"
LIVER_DIR = V2 / "anatomy_priors/atlas_1mm_liver"
FM_DIR = V2 / "oof_probs/zeroshot_atlasnet_raw"
SPLITS = REPO / "artifacts/splits_5fold.json"
OOF = WORK / "oof_probs_teammate"
OUT = WORK / "tf_v5_ctta_and_final"


def _blend3(args) -> str:
    cid, paths, ws, dst_dir = args
    w = np.asarray(ws, dtype=np.float32)
    w = w / w.sum()
    acc = None
    for p, wi in zip(paths, w):
        arr = load_prob_volume(Path(p) / f"{cid}.npz")
        acc = (wi * arr) if acc is None else (acc + wi * arr)
    dst = Path(dst_dir) / f"{cid}.npz"
    tmp = Path(dst_dir) / f".{cid}.tmp.{os.getpid()}.npz"
    with open(tmp, "wb") as f:
        np.savez_compressed(f, probabilities=np.transpose(acc, (2, 1, 0)).astype(np.float16))
    os.replace(tmp, dst)
    return cid


def build_blend(all_ids, dirs, ws, dst_dir: Path) -> Path:
    dst_dir.mkdir(parents=True, exist_ok=True)
    tasks = [(c, [str(d) for d in dirs], ws, str(dst_dir)) for c in all_ids if not (dst_dir / f"{c}.npz").is_file()]
    if tasks:
        with ProcessPoolExecutor(max_workers=16) as ex:
            list(ex.map(_blend3, tasks))
    return dst_dir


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
    OUT.mkdir(parents=True, exist_ok=True)

    p01 = OOF / "01_M5L_mw_500_std"
    p01_m = OOF / "01_M5L_mw_500_hu_m12"
    p01_p = OOF / "01_M5L_mw_500_hu_p12"
    p02 = OOF / "02_M5L_raw_500_std"
    p03 = OOF / "03_M3_mw_250_std"

    # 1) Build Contrast-TTA (+/-12 HU) on 01_M5L_mw_500 (fixed physical windows -> benefits directly from HU shift TTA!)
    print("=== Building Contrast-TTA (+/-12 HU) probability volumes ===", flush=True)
    p01_ctta = build_blend(all_ids, [p01, p01_m, p01_p], [0.50, 0.25, 0.25], OUT / "probs/01_ctta")
    champ_ctta = build_blend(all_ids, [p01_ctta, p02, p03], [1.0, 1.0, 1.0], OUT / "probs/champ3_01ctta_arith")

    # 2) Run strict outer 5-fold Nested CV on:
    #   (a) Single-model 01 Contrast-TTA + Hyst v3 (clean single-model TTA proof vs 01_std 0.6185!)
    #   (b) Champ3 (01_ctta + 02 + 03) + Hyst v3 (Track 1 pure zero-external-weight Contrast-TTA!)
    #   (c) Champ3 (01_ctta + 02 + 03) + V5 DualVerify (Track 2 Contrast-TTA + 1mm LiverGate + 8% Intra-Hepatic ZS!)
    print("=== Running Nested-CV calibrations ===", flush=True)
    c_01_ctta = nested_cv_calibrate(SPLITS, p01_ctta, GT_DIR, OUT / "01_ctta_v3", workers=16, grid_preset="v3")
    m01 = c_01_ctta["nested_cv_oof_metrics"]
    print("OFFICIAL 01_ctta_v3:", {k: round(float(m01[k]), 4) for k in RANKED_METRICS}, "Mean6=", round(float(np.mean([m01[k] for k in RANKED_METRICS])), 4), flush=True)

    c_ch_ctta_v3 = nested_cv_calibrate(SPLITS, champ_ctta, GT_DIR, OUT / "champ3_01ctta_v3", workers=16, grid_preset="v3")
    mc3 = c_ch_ctta_v3["nested_cv_oof_metrics"]
    print("OFFICIAL champ3_01ctta_v3:", {k: round(float(mc3[k]), 4) for k in RANKED_METRICS}, "Mean6=", round(float(np.mean([mc3[k] for k in RANKED_METRICS])), 4), flush=True)

    s_ctta_v5_m6 = nested_cv_calibrate_v5(
        SPLITS, champ_ctta, GT_DIR, CT_DIR, LIVER_DIR, FM_DIR, OUT / "champ3_01ctta_v5_m6",
        mode="full", workers=16, select_by="mean6", run_official=True,
    )
    mv5 = s_ctta_v5_m6["official_oof"]
    print("OFFICIAL champ3_01ctta_v5_m6:", {k: round(float(mv5[k]), 4) for k in RANKED_METRICS}, "Mean6=", round(float(s_ctta_v5_m6["mean6"]), 4), "Emp=", s_ctta_v5_m6["empty_perfect"], flush=True)

    # 3) Also compute Center-Stratified (Egypt 60 / China 20) official metrics + Paired stats vs B1_raw & TF0_Champ3
    #    for BOTH our 0.6715 Champion (`V5_T2_Equal_DualVerify_m6`) AND `champ3_01ctta_v5_m6`!
    meta = {r["case_id"]: r for r in csv.DictReader((V2 / "splits/case_metadata.csv").open())}
    egypt_ids = [c for c in all_ids if meta[c]["center"] == "egypt"]
    china_ids = [c for c in all_ids if meta[c]["center"] == "china"]

    strat_targets = {
        "TF0_Base_Champ3_HystV3": WORK / "tf_champion_80/evals/TF0_Base_Champ3_HystV3/nested_oof_predictions",
        "V5_T2_Equal_LiverGate_rank": WORK / "tf_v5_dual_verify/V5_T2_Equal_LiverGate_rank/nested_oof_predictions",
        "V5_T2_Equal_DualVerify_m6": WORK / "tf_v5_dual_verify/V5_T2_Equal_DualVerify_m6/nested_oof_predictions",
        "V5_T2_Weighted_DualVerify_m6": WORK / "tf_v5_dual_verify/V5_T2_Weighted_DualVerify_m6/nested_oof_predictions",
        "champ3_01ctta_v3": OUT / "champ3_01ctta_v3/nested_oof_predictions",
        "champ3_01ctta_v5_m6": OUT / "champ3_01ctta_v5_m6/nested_oof_predictions",
    }

    strat_jobs = []
    for name, pdir in strat_targets.items():
        strat_jobs.append((name, "egypt", egypt_ids, pdir, OUT / "stratified" / name / "egypt"))
        strat_jobs.append((name, "china", china_ids, pdir, OUT / "stratified" / name / "china"))

    def _run_st(j):
        name, sub, cids, pdir, odir = j
        m = run_official_eval(cids, pdir, GT_DIR, odir)
        return name, sub, m

    strat_out: dict = {}
    with ThreadPoolExecutor(max_workers=12) as tp:
        for name, sub, m in tp.map(_run_st, strat_jobs):
            strat_out.setdefault(name, {})[sub] = {**{k: round(float(m[k]), 4) for k in RANKED_METRICS}, "mean6": round(float(np.mean([m[k] for k in RANKED_METRICS])), 4)}

    # Also compute exact 4-size-bin strict recall & empty-scan count for all 6 systems!
    for name, pdir in strat_targets.items():
        d = run_diagnostics(all_ids, pdir, GT_DIR, OUT / "stratified" / name / "diag_all80")
        strat_out[name]["diagnostics"] = d

    (OUT / "stratified_summary.json").write_text(json.dumps(strat_out, indent=2), encoding="utf-8")
    print("=== STRATIFIED SUMMARY COMPLETE ===", flush=True)
    for name, v in strat_out.items():
        eg = v["egypt"]; ch = v["china"]
        print(f"  {name:30s} | Egypt: Dsc={eg['lesion_dice_per_case']:.4f} P.5={eg['lesion_precision']:.4f} M6={eg['mean6']:.4f} | China: Dsc={ch['lesion_dice_per_case']:.4f} P.5={ch['lesion_precision']:.4f} M6={ch['mean6']:.4f}", flush=True)


if __name__ == "__main__":
    main()
