"""Fast exact Nested-CV 80-case preview of Training-Free methods on teammate 01_M5L_mw_500_std."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import json
from pathlib import Path
import sys

import numpy as np

REPO = Path("/m2v_intern_v3/yeyuxiao/verl-omni-1130h3/codex/1212在润泽ckpt基础上继续构建/ELEC5690-Project")
sys.path.insert(0, str(REPO / "src"))

from trials_g02.eval.official_eval import RANKED_METRICS
from trials_g02.postprocess.calibrate import _aggregate_case_stats, _rank_candidates, load_prob_volume
from trials_g02.postprocess.training_free import SoftAnatomyConfig, _eval_case_v4_worker, build_v4_grid

WORK = Path("/m2v_intern_v3/yeyuxiao/verl-omni-1130h3/codex/1212在润泽ckpt基础上继续构建")
V2 = Path("/m2v_intern_v3/yeyuxiao/verl-omni-1130h3/codex/1210悉尼做xiaomeng项目/v2")
CT_DIR = Path("/m2v_intern_v3/yeyuxiao/verl-omni-1130h3/codex/1210悉尼做xiaomeng项目/data/TriALS-Seg/Dataset_TriALS/imagesTr")
splits = json.loads((REPO / "artifacts/splits_5fold.json").read_text())
all_ids = [c for s in splits for c in s["val"]]
P01 = WORK / "oof_probs_teammate/01_M5L_mw_500_std"
GT = V2 / "splits/references"
PRIORS = V2 / "anatomy_priors"


def _mk_zs_one(args: tuple[str, float, str]) -> None:
    cid, alpha, dst_str = args
    out_p = Path(dst_str) / f"{cid}.npz"
    if out_p.is_file():
        return
    p1 = load_prob_volume(P01 / f"{cid}.npz")
    pz = np.load(str(V2 / "oof_probs/zeroshot_atlasnet_raw" / f"{cid}.npz"))["prob_u8"].astype(np.float32) / 255.0
    np.savez_compressed(out_p, probabilities=np.transpose((1.0 - alpha) * p1 + alpha * pz, (2, 1, 0)).astype(np.float16))


def make_zs(alpha: float) -> Path:
    dst = WORK / f"tf_eval_01_pilot/probs_01_plus_zs{int(round(alpha*100)):02d}"
    dst.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=16) as ex:
        list(ex.map(_mk_zs_one, [(c, alpha, str(dst)) for c in all_ids]))
    return dst


def main() -> None:
    zs10 = make_zs(0.10)
    zs15 = make_zs(0.15)
    specs = [
        ("01_Base_V3_ref", P01, SoftAnatomyConfig(), False),
        ("01_+HU_Gate_V4", P01, SoftAnatomyConfig(use_hu_tissue_gate=True), False),
        ("01_+NegOrgExcl", P01, SoftAnatomyConfig(use_hu_tissue_gate=True, use_organ_exclusion=True, use_soft_liver_gate=False), False),
        ("01_+SoftAnat_V4", P01, SoftAnatomyConfig(use_hu_tissue_gate=True, use_organ_exclusion=True, use_soft_liver_gate=True), True),
        ("01_+ZS10+SoftAnat_V4", zs10, SoftAnatomyConfig(use_hu_tissue_gate=True, use_organ_exclusion=True, use_soft_liver_gate=True), True),
        ("01_+ZS15+SoftAnat_V4", zs15, SoftAnatomyConfig(use_hu_tissue_gate=True, use_organ_exclusion=True, use_soft_liver_gate=True), True),
    ]
    for name, pdir, acfg, use_sp in specs:
        grid = build_v4_grid(has_liver_prior=use_sp)
        gd = [asdict(g) for g in grid]
        ad = asdict(acfg)
        tasks = [(c, str(pdir), str(GT), str(CT_DIR), str(PRIORS), ad, gd) for c in all_ids]
        cache = {}
        with ProcessPoolExecutor(max_workers=16) as ex:
            for c, st in ex.map(_eval_case_v4_worker, tasks):
                cache[c] = st
        oof_stats = []
        for sp in splits:
            cands = [{"config": cd, "metrics": _aggregate_case_stats([cache[c][gi] for c in sp["train"]])} for gi, cd in enumerate(gd)]
            best_cd = _rank_candidates(cands)[0]["config"]
            best_gi = gd.index(best_cd)
            for c in sp["val"]:
                oof_stats.append(cache[c][best_gi])
        m = _aggregate_case_stats(oof_stats)
        m6 = float(np.mean([m[k] for k in RANKED_METRICS]))
        emp_ok = sum(1 for st in oof_stats if st["fn0"] == 0 and st["tp0"] == 0 and st["case_dice"] == 1.0)
        print(
            f"{name:22s} | Dsc={m['lesion_dice_per_case']:.4f} LD={m['lesion_dice']:.4f} "
            f"P.5={m['lesion_precision']:.4f} P0={m['lesion_precision_greater_zero']:.4f} "
            f"R.5={m['lesion_recall']:.4f} R0={m['lesion_recall_greater_zero']:.4f} | Mean6={m6:.4f} | Emp={emp_ok}/6",
            flush=True,
        )


if __name__ == "__main__":
    main()
