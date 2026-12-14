"""Aggregate error-mechanism audit on TF0 (Champion 3-model + Hyst v3) to guide principled Training-Free design."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import csv
from pathlib import Path
import nibabel as nib
import numpy as np
from scipy.ndimage import label as cc_label

WORK = Path("/m2v_intern_v3/yeyuxiao/verl-omni-1130h3/codex/1212在润泽ckpt基础上继续构建")
V2 = Path("/m2v_intern_v3/yeyuxiao/verl-omni-1130h3/codex/1210悉尼做xiaomeng项目/v2")
META = {r["case_id"]: r for r in csv.DictReader((V2 / "splits/case_metadata.csv").open())}
PRED_DIR = WORK / "tf_champion_80/evals/TF0_Base_Champ3_HystV3/nested_oof_predictions"
F0_DIR = WORK / "tf_champion_80/probs/F0_equal_arith"


def _audit_case(r: dict) -> dict:
    c = r["Image_gt"]
    dsc = float(r["DSC"])
    is_pos = int(META[c]["is_positive"])
    gt = np.asarray(nib.load(META[c]["label_path"]).dataobj) > 0
    pm = np.asarray(nib.load(str(PRED_DIR / f"{c}.nii.gz")).dataobj) > 0
    liv = np.asarray(nib.load(str(V2 / "anatomy_priors/atlas_1mm_liver" / f"{c}.nii.gz")).dataobj) > 0
    p_f0 = np.load(str(F0_DIR / f"{c}.npz"))["probabilities"].transpose(2, 1, 0).astype(np.float32)
    p_zs = np.load(str(V2 / "oof_probs/zeroshot_atlasnet_raw" / f"{c}.npz"))["prob_u8"].astype(np.float32) / 255.0

    res = {
        "case": c,
        "center": META[c]["center"],
        "is_pos": is_pos,
        "dsc": dsc,
        "pred_vox": int(pm.sum()),
        "in_liv_vox": int((pm & liv).sum()),
        "max_p_all": float(p_f0.max()),
        "max_p_liv": float(p_f0[liv].max()) if liv.any() else 0.0,
        "max_zs_liv": float(p_zs[liv].max()) if liv.any() else 0.0,
        "fp_out_liv": 0,
        "fp_in_liv": 0,
        "fp_in_liv_no_zs": 0,
        "fn_total": 0,
        "fn_f0_ge30": 0,
        "fn_zs_ge50": 0,
        "fn_zs_ge70": 0,
        "tp_in_liv_no_zs": 0,
        "tp_total": 0,
    }
    pcc, np_ = cc_label(pm)
    for cid in range(1, np_ + 1):
        cm = pcc == cid
        if not (cm & gt).any():
            if (cm & liv).sum() < 0.2 * cm.sum():
                res["fp_out_liv"] += 1
            else:
                res["fp_in_liv"] += 1
                if p_zs[cm].max() < 0.15:
                    res["fp_in_liv_no_zs"] += 1
        else:
            res["tp_total"] += 1
            if p_zs[cm].max() < 0.15:
                res["tp_in_liv_no_zs"] += 1

    gcc, ng_ = cc_label(gt)
    for gid in range(1, ng_ + 1):
        gm = gcc == gid
        if not (gm & pm).any():
            res["fn_total"] += 1
            if p_f0[gm].max() >= 0.30:
                res["fn_f0_ge30"] += 1
            if p_zs[gm].max() >= 0.50:
                res["fn_zs_ge50"] += 1
            if p_zs[gm].max() >= 0.70:
                res["fn_zs_ge70"] += 1
    return res


def main() -> None:
    tf0_csv = WORK / "tf_champion_80/evals/TF0_Base_Champ3_HystV3/nested_oof_official_metrics/per_case_metrics.csv"
    rows = list(csv.DictReader(tf0_csv.open()))
    with ProcessPoolExecutor(max_workers=16) as ex:
        out = list(ex.map(_audit_case, rows))

    print("=== 6 EMPTY SCANS IN TF0 ===")
    for r in out:
        if r["is_pos"] == 0:
            print(
                f"  {r['case']:10s} DSC={r['dsc']:.2f} pred_vox={r['pred_vox']:6d} in_liv={r['in_liv_vox']:6d} "
                f"max_p_all={r['max_p_all']:.3f} max_p_liv={r['max_p_liv']:.3f} max_zs_liv={r['max_zs_liv']:.3f}"
            )

    fp_out = sum(r["fp_out_liv"] for r in out)
    fp_in = sum(r["fp_in_liv"] for r in out)
    fp_in_nozs = sum(r["fp_in_liv_no_zs"] for r in out)
    tp_tot = sum(r["tp_total"] for r in out)
    tp_nozs = sum(r["tp_in_liv_no_zs"] for r in out)
    fn_tot = sum(r["fn_total"] for r in out)
    fn_f30 = sum(r["fn_f0_ge30"] for r in out)
    fn_z50 = sum(r["fn_zs_ge50"] for r in out)
    fn_z70 = sum(r["fn_zs_ge70"] for r in out)

    print("=== PURE FP ANATOMY (IoU=0) ===")
    print(f"  Total pure FPs = {fp_out + fp_in}: extra-hepatic (<20% liver) = {fp_out}, intra-hepatic = {fp_in}")
    print(f"  Intra-hepatic FPs with ZS-Atlas max<0.15: {fp_in_nozs}/{fp_in}  (vs TPs with ZS-Atlas max<0.15: {tp_nozs}/{tp_tot})")
    print("=== MISSED GT LESIONS (IoU=0 FNs) ===")
    print(f"  Total pure FNs = {fn_tot}: Champ3 peak>=0.30: {fn_f30} | Frozen ZS-Atlas >=0.50: {fn_z50}, >=0.70: {fn_z70}")


if __name__ == "__main__":
    main()
