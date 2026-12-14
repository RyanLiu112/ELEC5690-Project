"""Fast 16-core 80-case strict 5-fold Nested-CV Training-Free benchmark on teammate's 01_M5L_mw_500_std."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from trials_g02.eval.official_eval import RANKED_METRICS
from trials_g02.postprocess.calibrate import nested_cv_calibrate
from trials_g02.postprocess.training_free import SoftAnatomyConfig, nested_cv_calibrate_v4

WORK = Path("/m2v_intern_v3/yeyuxiao/verl-omni-1130h3/codex/1212在润泽ckpt基础上继续构建")
V2 = Path("/m2v_intern_v3/yeyuxiao/verl-omni-1130h3/codex/1210悉尼做xiaomeng项目/v2")
DATA_ROOT = Path("/m2v_intern_v3/yeyuxiao/verl-omni-1130h3/codex/1210悉尼做xiaomeng项目/data/TriALS-Seg/Dataset_TriALS")
SPLITS = REPO_ROOT / "artifacts/splits_5fold.json"
GT_DIR = V2 / "splits/references"
CT_DIR = DATA_ROOT / "imagesTr"
PRIORS = V2 / "anatomy_priors"
P01 = WORK / "oof_probs_teammate/01_M5L_mw_500_std"
OUT = WORK / "tf_eval_01_pilot"
OUT.mkdir(parents=True, exist_ok=True)


def make_zs_blended(alpha: float) -> Path:
    from concurrent.futures import ProcessPoolExecutor
    from trials_g02.postprocess.calibrate import load_prob_volume

    dst_dir = OUT / f"probs_01_plus_zs{int(round(alpha*100)):02d}"
    dst_dir.mkdir(parents=True, exist_ok=True)
    splits = json.loads(SPLITS.read_text())
    all_ids = [c for s in splits for c in s["val"]]

    def _one(cid: str) -> str:
        out_p = dst_dir / f"{cid}.npz"
        if out_p.is_file():
            return cid
        p1 = load_prob_volume(P01 / f"{cid}.npz")
        u8 = np.load(str(V2 / "oof_probs/zeroshot_atlasnet_raw" / f"{cid}.npz"))["prob_u8"]
        pz = u8.astype(np.float32) / 255.0
        blended = (1.0 - alpha) * p1 + alpha * pz
        np.savez_compressed(out_p, probabilities=np.transpose(blended, (2, 1, 0)).astype(np.float16))
        return cid

    with ProcessPoolExecutor(max_workers=16) as pool:
        list(pool.map(_one, all_ids))
    return dst_dir


def main() -> None:
    print("=== [1] Reproducing teammate 01_M5L_mw_500 + Hyst v3 (exact Nested 5-Fold CV) ===", flush=True)
    c0 = nested_cv_calibrate(SPLITS, P01, GT_DIR, OUT / "01_base_v3", workers=16, grid_preset="v3")
    m0 = c0["nested_cv_oof_metrics"]
    print("BASE_V3:", {k: round(float(m0[k]), 4) for k in RANKED_METRICS}, "Mean6=", round(float(np.mean([m0[k] for k in RANKED_METRICS])), 4), flush=True)

    print("=== [2] + Pure HU Tissue Gate (0 external weights) + Hyst v4 (Nested 5-Fold CV) ===", flush=True)
    c_hu = nested_cv_calibrate_v4(
        SPLITS, P01, GT_DIR, OUT / "01_hu_v4",
        anat_cfg=SoftAnatomyConfig(use_hu_tissue_gate=True),
        ct_dir=CT_DIR, priors_root=None, workers=16, use_v4_spatial_grid=False,
    )
    m1 = c_hu["nested_cv_oof_metrics"]
    print("HU_V4:  ", {k: round(float(m1[k]), 4) for k in RANKED_METRICS}, "Mean6=", round(float(np.mean([m1[k] for k in RANKED_METRICS])), 4), flush=True)

    print("=== [3] + TA-Approved Soft 1mm Liver + 104-Organ Exclusion + Spatially-Adaptive Hyst v4 ===", flush=True)
    c_an = nested_cv_calibrate_v4(
        SPLITS, P01, GT_DIR, OUT / "01_soft_anat_v4",
        anat_cfg=SoftAnatomyConfig(
            use_hu_tissue_gate=True, use_organ_exclusion=True, excl_factor=0.15,
            use_soft_liver_gate=True, safe_margin_mm=15.0, decay_tau_mm=18.0, floor_weight=0.05,
        ),
        ct_dir=CT_DIR, priors_root=PRIORS, workers=16, use_v4_spatial_grid=True,
    )
    m2 = c_an["nested_cv_oof_metrics"]
    print("ANAT_V4:", {k: round(float(m2[k]), 4) for k in RANKED_METRICS}, "Mean6=", round(float(np.mean([m2[k] for k in RANKED_METRICS])), 4), flush=True)

    print("=== [4] + Frozen Zero-Shot AtlasNet Calibration (10%) + Soft Anatomy + Hyst v4 ===", flush=True)
    p_zs = make_zs_blended(0.10)
    c_zs = nested_cv_calibrate_v4(
        SPLITS, p_zs, GT_DIR, OUT / "01_zs10_anat_v4",
        anat_cfg=SoftAnatomyConfig(
            use_hu_tissue_gate=True, use_organ_exclusion=True, excl_factor=0.15,
            use_soft_liver_gate=True, safe_margin_mm=15.0, decay_tau_mm=18.0, floor_weight=0.05,
        ),
        ct_dir=CT_DIR, priors_root=PRIORS, workers=16, use_v4_spatial_grid=True,
    )
    m3 = c_zs["nested_cv_oof_metrics"]
    print("ZS10_V4:", {k: round(float(m3[k]), 4) for k in RANKED_METRICS}, "Mean6=", round(float(np.mean([m3[k] for k in RANKED_METRICS])), 4), flush=True)


if __name__ == "__main__":
    main()
