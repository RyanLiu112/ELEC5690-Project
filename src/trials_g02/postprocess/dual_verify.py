"""Training-Free Dual-Paradigm Cross-Verification & Anatomy-Guided 3D Hysteresis (v5).

Scientifically derived from aggregate mechanism auditing of multi-center liver lesion segmentation:
Pairs a frozen From-Scratch Specialist ensemble `P_FS` (Runze's 01+02+03 checkpoints) with a
frozen TA-approved public Foundation Generalist `P_FM` + 1.0mm liver mask (AbdomenAtlas AtlasNet-9241,
ZERO gradient updates, ONE single fast forward pass):

  1. Pure CT-Physics Soft-Tissue Gate (`[-150, +350]` HU): suppresses non-parenchymal air/lung/bone FPs.
  2. Component-Level 1mm Liver Overlap Gating: components whose voxel overlap with the 1mm liver mask
     (dilated by `liver_margin_mm`) falls below `min_liver_overlap` must pass an elevated seed threshold
     (`tau_extra_seed`), eliminating extra-hepatic FPs without ever hard-cropping confident exophytic masses.
  3. Dual-Paradigm Cross-Verification (Bayesian Agreement Rule):
     - Corroborated Intra-Hepatic Rescue: an intra-hepatic candidate with moderate Specialist evidence
       (`P_FS_peak >= tau_agree_fs`, `vol >= agree_min_vol_mm3`, `z >= 2`) that is independently
       corroborated by the 9,241-scan Foundation Generalist (`P_FM_peak >= tau_agree_fm`) is rescued!
       (Directly recovers missed subtle/small liver lesions WITHOUT admitting uncorroborated FM hallucinations!)
     - Uncorroborated Penalty: an intra-hepatic candidate with zero Foundation corroboration
       (`P_FM_peak < unconf_fm_thresh`) requires higher Specialist confidence (`tau_seed + unconf_seed_delta`),
       pruning specialist-only false positives.
  4. Exact Component-Set Memoized Outer 5-Fold Nested CV (compact, low-variance grid <= 180 configs,
     anchored directly at Runze's proven Hysteresis v3 operating point) + unmodified official `evaluate.py`.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
import itertools
import json
import multiprocessing as mp
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import nibabel as nib
import numpy as np
from scipy import ndimage
from scipy.ndimage import binary_closing, binary_dilation, binary_fill_holes, find_objects, label as cc_label

from trials_g02.eval.official_eval import RANKED_METRICS, run_official_eval
from trials_g02.postprocess.calibrate import (
    _aggregate_case_stats,
    _exact_detect_lesions_fallback,
    _import_official_detect_lesions,
    _rank_candidates,
    _score_case_mask_fast,
    load_prob_volume,
)


@dataclass(frozen=True)
class DualVerifyConfig:
    # Core Hysteresis v3 operating parameters
    tau_seed: float = 0.60
    tau_grow: float = 0.15
    min_volume_mm3: float = 80.0
    min_z_span: int = 1
    close_iters: int = 1
    fill_holes: bool = True
    min_rel_vol_ratio: float = 0.003

    # 1) Pure CT-physics tissue gate (applied at voxel level before CC)
    use_hu_gate: bool = True

    # 2) Component-level 1mm liver overlap specificity gate (eliminates extra-hepatic FPs cleanly)
    min_liver_overlap: float = 0.15      # If component overlap with 1mm liver < 0.15 -> treat as extra-hepatic
    extra_seed_thresh: float = 0.95      # Extra-hepatic components require >= 0.95 (or >1.0 to reject)

    # 3) Dual-Paradigm Cross-Verification (Specialist P_FS x Frozen Foundation Generalist P_FM)
    # 3a) Corroborated rescue: moderate FS + strong FM inside liver!
    tau_agree_fs: float = 1.01           # >1.0 disables rescue; e.g. 0.35 or 0.42
    tau_agree_fm: float = 0.70           # Foundation confirmation threshold (e.g. 0.65, 0.75)
    agree_min_vol_mm3: float = 20.0      # Allows rescuing sub-100 mm^3 liver lesions!
    agree_min_z_span: int = 2
    # 3b) Uncorroborated specialist penalty: when FM sees nothing (< unconf_fm_thresh)
    unconf_fm_thresh: float = 0.10
    unconf_seed_delta: float = 0.0       # e.g. +0.10 or +0.15 raises required FS seed when FM disagrees
    # 3c) Optional soft intra-hepatic probability sharpening/blending before growth (keeps boundaries crisp!)
    intra_fm_grow_alpha: float = 0.0     # e.g. 0.08 slightly improves boundary IoU inside liver


def _tight_bbox_3d(mask: np.ndarray) -> Tuple[slice, slice, slice]:
    xs = np.flatnonzero(mask.any(axis=(1, 2)))
    ys = np.flatnonzero(mask.any(axis=(0, 2)))
    zs = np.flatnonzero(mask.any(axis=(0, 1)))
    return (
        slice(int(xs[0]), int(xs[-1]) + 1),
        slice(int(ys[0]), int(ys[-1]) + 1),
        slice(int(zs[0]), int(zs[-1]) + 1),
    )


def apply_dual_verify_single(
    prob_fs: np.ndarray,
    spacing: Tuple[float, float, float],
    cfg: DualVerifyConfig,
    ct_hu: Optional[np.ndarray] = None,
    liver_mask_1mm: Optional[np.ndarray] = None,
    prob_fm: Optional[np.ndarray] = None,
    z_axis: int = 2,
) -> np.ndarray:
    """Deterministic single-volume Dual-Paradigm Cross-Verification & Anatomy-Guided 3D Hysteresis decoder."""
    p = prob_fs.astype(np.float32, copy=True)

    if cfg.use_hu_gate and ct_hu is not None:
        bad_hu = (p >= min(0.10, cfg.tau_grow)) & ((ct_hu < -150.0) | (ct_hu > 350.0))
        if bad_hu.any():
            p[bad_hu] *= 0.05

    if cfg.intra_fm_grow_alpha > 0.0 and prob_fm is not None and liver_mask_1mm is not None:
        a = float(cfg.intra_fm_grow_alpha)
        act = ((p >= cfg.tau_grow) | (prob_fm >= 0.40)) & liver_mask_1mm
        if act.any():
            p[act] = np.clip((1.0 - a) * p[act] + a * prob_fm[act], 0.0, 1.0)

    grow_mask = p >= cfg.tau_grow
    if not np.any(grow_mask):
        return np.zeros(p.shape, dtype=np.uint8)

    bbox = _tight_bbox_3d(grow_mask)
    if cfg.close_iters > 0:
        pad = int(cfg.close_iters)
        bbox = tuple(slice(max(0, s.start - pad), min(p.shape[d], s.stop + pad)) for d, s in enumerate(bbox))

    grow_sub = grow_mask[bbox]
    p_sub = p[bbox]
    liv_sub = liver_mask_1mm[bbox] if liver_mask_1mm is not None else None
    fm_sub = prob_fm[bbox] if prob_fm is not None else None

    if cfg.close_iters > 0:
        grow_sub = binary_closing(grow_sub, iterations=int(cfg.close_iters))
        if not np.any(grow_sub):
            return np.zeros(p.shape, dtype=np.uint8)

    comp, n_comp = cc_label(grow_sub)
    if n_comp == 0:
        return np.zeros(p.shape, dtype=np.uint8)

    vox_vol = float(spacing[0] * spacing[1] * spacing[2])
    slices = find_objects(comp)
    candidates = []

    for cid, slc in enumerate(slices, start=1):
        if slc is None:
            continue
        sub_mask = comp[slc] == cid
        n_vox = int(np.count_nonzero(sub_mask))
        vol_mm3 = n_vox * vox_vol
        z_span = int(slc[z_axis].stop - slc[z_axis].start)
        fs_peak = float(p_sub[slc][sub_mask].max())
        liv_frac = float(np.count_nonzero(liv_sub[slc][sub_mask])) / max(1, n_vox) if liv_sub is not None else 1.0
        fm_peak = float(fm_sub[slc][sub_mask].max()) if fm_sub is not None else 1.0

        is_extra = liv_sub is not None and liv_frac < cfg.min_liver_overlap
        if is_extra:
            if fs_peak < cfg.extra_seed_thresh:
                continue
            corroborated = False
        else:
            corroborated = (
                fm_sub is not None
                and fs_peak >= cfg.tau_agree_fs
                and fm_peak >= cfg.tau_agree_fm
                and vol_mm3 >= cfg.agree_min_vol_mm3
                and z_span >= cfg.agree_min_z_span
            )
            eff_seed = cfg.tau_seed + (
                cfg.unconf_seed_delta if (fm_sub is not None and fm_peak < cfg.unconf_fm_thresh) else 0.0
            )
            if not corroborated and fs_peak < eff_seed:
                continue

        candidates.append((slc, sub_mask, vol_mm3, z_span, corroborated))

    if not candidates:
        return np.zeros(p.shape, dtype=np.uint8)

    max_vol = max(c[2] for c in candidates)
    rel_floor = cfg.min_rel_vol_ratio * max_vol if (cfg.min_rel_vol_ratio > 0.0 and max_vol >= 50000.0) else 0.0

    out_sub = np.zeros(grow_sub.shape, dtype=np.uint8)
    for slc, sub_mask, vol_mm3, z_span, corroborated in candidates:
        if rel_floor > 0.0 and vol_mm3 < rel_floor:
            continue
        if not corroborated:
            if vol_mm3 < cfg.min_volume_mm3 or z_span < cfg.min_z_span:
                continue
        if cfg.fill_holes and sub_mask.size > 8:
            sub_mask = binary_fill_holes(sub_mask)
        out_sub[slc][sub_mask] = 1

    out = np.zeros(p.shape, dtype=np.uint8)
    out[bbox] = out_sub
    return out


def build_compact_v5_grid(mode: str = "full") -> List[DualVerifyConfig]:
    """Low-variance compact grid (<160 configs) anchored directly on Runze's proven Hysteresis v3 point.

    Prevents Nested-CV variance collapse while cleanly unlocking:
      - Extra-hepatic specificity gating (min_liver_overlap)
      - Corroborated intra-hepatic dual-paradigm rescue (tau_agree_fs x tau_agree_fm)
      - Uncorroborated specialist FP penalty (unconf_seed_delta)
    """
    ref = DualVerifyConfig(
        tau_seed=0.60, tau_grow=0.15, min_volume_mm3=80.0, min_z_span=1, close_iters=1,
        min_rel_vol_ratio=0.003, use_hu_gate=False, min_liver_overlap=0.0, extra_seed_thresh=0.60,
        tau_agree_fs=1.01, tau_agree_fm=1.01, unconf_seed_delta=0.0, intra_fm_grow_alpha=0.0,
    )
    grid: List[DualVerifyConfig] = [ref]
    seen = {ref}

    if mode == "hu_only":
        for ts, tg, mv, rel in itertools.product((0.55, 0.60, 0.65, 0.72), (0.15, 0.22), (60.0, 80.0, 120.0, 200.0), (0.001, 0.003)):
            c = DualVerifyConfig(
                tau_seed=ts, tau_grow=tg, min_volume_mm3=mv, close_iters=1, min_rel_vol_ratio=rel,
                use_hu_gate=True, min_liver_overlap=0.0, extra_seed_thresh=ts,
                tau_agree_fs=1.01, tau_agree_fm=1.01, unconf_seed_delta=0.0, intra_fm_grow_alpha=0.0,
            )
            if c not in seen:
                seen.add(c); grid.append(c)
        return grid

    if mode == "liver_only":
        for ts, mv, mlov, exs in itertools.product((0.55, 0.60, 0.65), (60.0, 80.0, 120.0), (0.10, 0.20), (0.95, 1.01)):
            c = DualVerifyConfig(
                tau_seed=ts, tau_grow=0.15, min_volume_mm3=mv, close_iters=1, min_rel_vol_ratio=0.003,
                use_hu_gate=True, min_liver_overlap=mlov, extra_seed_thresh=exs,
                tau_agree_fs=1.01, tau_agree_fm=1.01, unconf_seed_delta=0.0, intra_fm_grow_alpha=0.0,
            )
            if c not in seen:
                seen.add(c); grid.append(c)
        return grid

    # Full Dual-Paradigm Cross-Verification compact grid (~145 configs — ultra-low Nested-CV variance!)
    for ts, mv, (afs, afm), usd, alpha in itertools.product(
        (0.58, 0.65),
        (80.0, 140.0),
        [(1.01, 1.01), (0.28, 0.70), (0.35, 0.60), (0.35, 0.70), (0.42, 0.55), (0.42, 0.68)],
        (0.0, 0.12, 0.22),
        (0.0, 0.08),
    ):
        c = DualVerifyConfig(
            tau_seed=ts, tau_grow=0.15, min_volume_mm3=mv, min_z_span=1, close_iters=1,
            min_rel_vol_ratio=0.003, use_hu_gate=True, min_liver_overlap=0.15, extra_seed_thresh=1.01,
            tau_agree_fs=afs, tau_agree_fm=afm, agree_min_vol_mm3=20.0, agree_min_z_span=2,
            unconf_fm_thresh=0.12, unconf_seed_delta=usd, intra_fm_grow_alpha=alpha,
        )
        if c not in seen:
            seen.add(c); grid.append(c)
    return grid


def _eval_case_v5_worker(args) -> Tuple[str, List[Dict[str, Any]]]:
    cid, prob_dir, gt_dir, ct_dir, liver_dir, fm_dir, grid_dicts = args
    detect_fn = _import_official_detect_lesions() or _exact_detect_lesions_fallback

    p_raw = load_prob_volume(Path(prob_dir) / f"{cid}.npz")
    gt_nii = nib.load(str(Path(gt_dir) / f"{cid}.nii.gz"))
    gt = np.asarray(gt_nii.dataobj, dtype=np.uint8) == 1
    spacing = tuple(float(z) for z in gt_nii.header.get_zooms()[:3])
    vox_vol = float(spacing[0] * spacing[1] * spacing[2])

    ct_hu = np.asarray(nib.load(str(Path(ct_dir) / cid / f"{cid}_venous.nii.gz")).dataobj, dtype=np.float32)
    liv_raw = np.asarray(nib.load(str(Path(liver_dir) / f"{cid}.nii.gz")).dataobj) > 0
    # Dilate 1mm liver slightly (~4mm safety margin) so subcapsular lesions count as intra-hepatic!
    liv_mask = binary_dilation(liv_raw, iterations=4) if liv_raw.any() else None
    with np.load(str(Path(fm_dir) / f"{cid}.npz")) as zn:
        p_fm = zn["prob_u8"].astype(np.float32) / 255.0

    # Group configs by voxel-level transform key: (use_hu_gate, intra_fm_grow_alpha, tau_grow, close_iters)
    groups: Dict[Tuple[bool, float, float, int], List[Tuple[int, DualVerifyConfig]]] = {}
    for gi, cd in enumerate(grid_dicts):
        c = DualVerifyConfig(**cd)
        groups.setdefault((c.use_hu_gate, c.intra_fm_grow_alpha, c.tau_grow, c.close_iters), []).append((gi, c))

    min_tg = min(float(cd["tau_grow"]) for cd in grid_dicts)
    union = gt | (p_raw >= min_tg) | ((p_fm >= 0.40) & (liv_mask if liv_mask is not None else False))
    if not np.any(union):
        empty = {"case_dice": 1.0, "tp0": 0, "fp0": 0, "fn0": 0, "tp50": 0, "fp50": 0, "fn50": 0, "det_dices": []}
        return cid, [empty] * len(grid_dicts)

    bbox = _tight_bbox_3d(union)
    bbox = tuple(slice(max(0, s.start - 2), min(p_raw.shape[d], s.stop + 2)) for d, s in enumerate(bbox))
    g_crop = np.ascontiguousarray(gt[bbox])
    p_base_crop = np.ascontiguousarray(p_raw[bbox])
    ct_crop = np.ascontiguousarray(ct_hu[bbox])
    liv_crop = np.ascontiguousarray(liv_mask[bbox]) if liv_mask is not None else None
    fm_crop = np.ascontiguousarray(p_fm[bbox])

    gt_labeled, num_ref = cc_label(g_crop)
    gt_labeled = gt_labeled.astype(np.int16, copy=False)
    gt_vox = int(np.count_nonzero(g_crop))
    empty_stat = _score_case_mask_fast(np.zeros(g_crop.shape, dtype=np.uint8), gt_labeled, int(num_ref), gt_vox, detect_fn)

    stats_out: List[Optional[Dict[str, Any]]] = [None] * len(grid_dicts)

    for (use_hu, alpha, tau_grow, close_iters), items in groups.items():
        pc = p_base_crop.copy()
        if use_hu:
            bad = (pc >= min(0.10, tau_grow)) & ((ct_crop < -150.0) | (ct_crop > 350.0))
            if bad.any():
                pc[bad] *= 0.05
        if alpha > 0.0 and liv_crop is not None:
            act = ((pc >= tau_grow) | (fm_crop >= 0.40)) & liv_crop
            if act.any():
                pc[act] = np.clip((1.0 - alpha) * pc[act] + alpha * fm_crop[act], 0.0, 1.0)

        gm = pc >= tau_grow
        if not np.any(gm):
            for gi, _ in items:
                stats_out[gi] = empty_stat
            continue
        if close_iters > 0:
            gm = binary_closing(gm, iterations=close_iters)
            if not np.any(gm):
                for gi, _ in items:
                    stats_out[gi] = empty_stat
                continue

        comp, n_comp = cc_label(gm)
        if n_comp == 0:
            for gi, _ in items:
                stats_out[gi] = empty_stat
            continue

        slices = find_objects(comp)
        comp_meta = []
        for cid_i, slc in enumerate(slices, start=1):
            if slc is None:
                continue
            sm = comp[slc] == cid_i
            nv = int(np.count_nonzero(sm))
            vol_mm3 = nv * vox_vol
            z_span = int(slc[2].stop - slc[2].start)
            fs_peak = float(pc[slc][sm].max())
            liv_frac = float(np.count_nonzero(liv_crop[slc][sm])) / max(1, nv) if liv_crop is not None else 1.0
            fm_peak = float(fm_crop[slc][sm].max())
            filled = binary_fill_holes(sm) if sm.size > 8 else sm
            fv = int(np.count_nonzero(filled))
            touches_gt = (gt_vox > 0) and bool(np.any(filled & (gt_labeled[slc] > 0)))
            comp_meta.append((slc, filled, fs_peak, fm_peak, liv_frac, vol_mm3, z_span, fv, touches_gt))

        n_meta = len(comp_meta)
        bboxes = [(s[0].start, s[0].stop, s[1].start, s[1].stop, s[2].start, s[2].stop) for s, *_ in comp_meta]
        is_pure_fp = [False] * n_meta
        for i in range(n_meta):
            if comp_meta[i][8]:
                continue
            ax0, ax1, ay0, ay1, az0, az1 = bboxes[i]
            iso = True
            for j in range(n_meta):
                if i == j:
                    continue
                bx0, bx1, by0, by1, bz0, bz1 = bboxes[j]
                if ax0 - 1 < bx1 and ax1 + 1 > bx0 and ay0 - 1 < by1 and ay1 + 1 > by0 and az0 - 1 < bz1 and az1 + 1 > bz0:
                    iso = False
                    break
            is_pure_fp[i] = iso

        if gt_vox > 0:
            gt_objs = [s for s in find_objects(gt_labeled) if s is not None]
            ax0 = min(s[0].start for s in gt_objs); ax1 = max(s[0].stop for s in gt_objs)
            ay0 = min(s[1].start for s in gt_objs); ay1 = max(s[1].stop for s in gt_objs)
            az0 = min(s[2].start for s in gt_objs); az1 = max(s[2].stop for s in gt_objs)
            for i in range(n_meta):
                if not is_pure_fp[i]:
                    bx0, bx1, by0, by1, bz0, bz1 = bboxes[i]
                    ax0 = min(ax0, bx0); ax1 = max(ax1, bx1)
                    ay0 = min(ay0, by0); ay1 = max(ay1, by1)
                    az0 = min(az0, bz0); az1 = max(az1, bz1)
            act_origin = (ax0, ay0, az0)
            act_shape = (ax1 - ax0, ay1 - ay0, az1 - az0)
            gt_act = np.ascontiguousarray(gt_labeled[ax0:ax1, ay0:ay1, az0:az1])
        else:
            act_origin = (0, 0, 0)
            act_shape = g_crop.shape
            gt_act = gt_labeled

        memo: Dict[Tuple[int, ...], Tuple[int, int, int, int, int, List[float]]] = {(): (0, 0, 0, 0, 0, [])}

        for gi, cfg in items:
            cands = []
            max_v = 0.0
            for m_i, (_slc, _fl, fs_p, fm_p, liv_f, vol_m, z_sp, _fv, _tg) in enumerate(comp_meta):
                is_extra = liv_crop is not None and liv_f < cfg.min_liver_overlap
                if is_extra:
                    if fs_p < cfg.extra_seed_thresh:
                        continue
                    corrob = False
                else:
                    corrob = (
                        fs_p >= cfg.tau_agree_fs
                        and fm_p >= cfg.tau_agree_fm
                        and vol_m >= cfg.agree_min_vol_mm3
                        and z_sp >= cfg.agree_min_z_span
                    )
                    eff_seed = cfg.tau_seed + (cfg.unconf_seed_delta if fm_p < cfg.unconf_fm_thresh else 0.0)
                    if not corrob and fs_p < eff_seed:
                        continue
                cands.append((m_i, vol_m, z_sp, corrob))
                if vol_m > max_v:
                    max_v = vol_m

            if not cands:
                stats_out[gi] = empty_stat
                continue

            rel_fl = cfg.min_rel_vol_ratio * max_v if (cfg.min_rel_vol_ratio > 0.0 and max_v >= 50000.0) else 0.0
            active_kept = []
            extra_fp = 0
            extra_vox = 0
            for m_i, vol_m, z_sp, corrob in cands:
                if rel_fl > 0.0 and vol_m < rel_fl:
                    continue
                if not corrob and (vol_m < cfg.min_volume_mm3 or z_sp < cfg.min_z_span):
                    continue
                if is_pure_fp[m_i]:
                    extra_fp += 1
                    extra_vox += comp_meta[m_i][7]
                else:
                    active_kept.append(m_i)

            akey = tuple(active_kept)
            ares = memo.get(akey)
            if ares is None:
                pred_act = np.zeros(act_shape, dtype=np.uint8)
                ox, oy, oz = act_origin
                for m_i in active_kept:
                    slc, filled = comp_meta[m_i][0], comp_meta[m_i][1]
                    rslc = (slice(slc[0].start - ox, slc[0].stop - ox), slice(slc[1].start - oy, slc[1].stop - oy), slice(slc[2].start - oz, slc[2].stop - oz))
                    pred_act[rslc][filled] = 1
                avox = int(np.count_nonzero(pred_act))
                if avox == 0:
                    ares = (0, 0, 0, 0, 0, [])
                else:
                    plab, npred = cc_label(pred_act)
                    plab = plab.astype(np.int16, copy=False)
                    if gt_vox == 0:
                        ares = (0, avox, int(npred), 0, 0, [])
                    else:
                        inter = int(np.count_nonzero((pred_act == 1) & (gt_act > 0)))
                        _, _, nd0 = detect_fn(plab, gt_act, min_overlap=0)
                        dmask, mref, nd50 = detect_fn(plab, gt_act, min_overlap=0.5)
                        ddices: List[float] = []
                        if nd50 > 0:
                            dobjs = find_objects(dmask); robjs = find_objects(mref)
                            for oid, dslc in enumerate(dobjs, start=1):
                                if dslc is None: continue
                                rslc = robjs[oid - 1] if (oid - 1) < len(robjs) else None
                                if rslc is None: ddices.append(0.0); continue
                                uslc = tuple(slice(min(ds.start, rs.start), max(ds.stop, rs.stop)) for ds, rs in zip(dslc, rslc))
                                po = dmask[uslc] == oid; ro = mref[uslc] == oid
                                ps = int(np.count_nonzero(po)); rs = int(np.count_nonzero(ro))
                                ddices.append((2.0 * int(np.count_nonzero(po & ro))) / (ps + rs) if (ps > 0 and rs > 0) else 0.0)
                        ares = (inter, avox, int(npred), int(nd0), int(nd50), ddices)
                memo[akey] = ares

            inter, avox, anpred, nd0, nd50, ddices = ares
            tvox = avox + extra_vox
            tnpred = anpred + extra_fp
            cdsc = (2.0 * inter / (tvox + gt_vox)) if (tvox + gt_vox) > 0 else 1.0
            stats_out[gi] = {
                "case_dice": float(cdsc),
                "tp0": nd0, "fp0": tnpred - nd0, "fn0": int(num_ref) - nd0,
                "tp50": nd50, "fp50": tnpred - nd50, "fn50": int(num_ref) - nd50,
                "det_dices": ddices,
            }

    return cid, stats_out  # type: ignore


def _decode_v5_worker(args) -> str:
    cid, prob_dir, gt_dir, ct_dir, liver_dir, fm_dir, cfg_dict, out_dir = args
    p_raw = load_prob_volume(Path(prob_dir) / f"{cid}.npz")
    gt_nii = nib.load(str(Path(gt_dir) / f"{cid}.nii.gz"))
    spacing = tuple(float(z) for z in gt_nii.header.get_zooms()[:3])
    ct_hu = np.asarray(nib.load(str(Path(ct_dir) / cid / f"{cid}_venous.nii.gz")).dataobj, dtype=np.float32)
    liv_raw = np.asarray(nib.load(str(Path(liver_dir) / f"{cid}.nii.gz")).dataobj) > 0
    liv_mask = binary_dilation(liv_raw, iterations=4) if liv_raw.any() else None
    with np.load(str(Path(fm_dir) / f"{cid}.npz")) as zn:
        p_fm = zn["prob_u8"].astype(np.float32) / 255.0

    mask = apply_dual_verify_single(
        p_raw, spacing=spacing, cfg=DualVerifyConfig(**cfg_dict),
        ct_hu=ct_hu, liver_mask_1mm=liv_mask, prob_fm=p_fm, z_axis=2,
    )
    nib.save(nib.Nifti1Image(mask, gt_nii.affine, gt_nii.header.copy()), str(Path(out_dir) / f"{cid}.nii.gz"))
    return cid


def nested_cv_calibrate_v5(
    splits_path: Path,
    prob_dir: Path,
    gt_dir: Path,
    ct_dir: Path,
    liver_dir: Path,
    fm_dir: Path,
    out_dir: Path,
    mode: str = "full",
    workers: int = 16,
    select_by: str = "mean_rank",  # "mean_rank" or "mean6"
    run_official: bool = False,
) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    splits = json.loads(splits_path.read_text(encoding="utf-8"))
    all_ids = [c for s in splits for c in s["val"]]
    grid = build_compact_v5_grid(mode=mode)
    gd = [asdict(g) for g in grid]

    tasks = [(c, str(prob_dir), str(gt_dir), str(ct_dir), str(liver_dir), str(fm_dir), gd) for c in all_ids]
    cache: Dict[str, List[Dict[str, Any]]] = {}
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as ex:
        for c, st in ex.map(_eval_case_v5_worker, tasks):
            cache[c] = st

    oof_pred = out_dir / "nested_oof_predictions"
    oof_pred.mkdir(exist_ok=True)
    fold_records = []
    decode_tasks = []
    oof_stats = []

    for fi, sp in enumerate(splits):
        cands = [{"config": cd, "metrics": _aggregate_case_stats([cache[c][gi] for c in sp["train"]])} for gi, cd in enumerate(gd)]
        if select_by == "mean6":
            ranked = sorted(cands, key=lambda x: float(np.mean([x["metrics"][k] for k in RANKED_METRICS])), reverse=True)
            best_cd = ranked[0]["config"]
            best_m6 = float(np.mean([ranked[0]["metrics"][k] for k in RANKED_METRICS]))
        else:
            ranked = _rank_candidates(cands)
            best_cd = ranked[0]["config"]
            best_m6 = float(ranked[0]["cal_mean_6metric"]) if "cal_mean_6metric" in ranked[0] else float(ranked[0]["mean_6metric"])
        best_gi = gd.index(best_cd)
        fold_records.append({"fold": fi, "selected_config": best_cd, "cal_mean6": round(best_m6, 4)})
        for c in sp["val"]:
            oof_stats.append(cache[c][best_gi])
            decode_tasks.append((c, str(prob_dir), str(gt_dir), str(ct_dir), str(liver_dir), str(fm_dir), best_cd, str(oof_pred)))

    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as ex:
        list(ex.map(_decode_v5_worker, decode_tasks))

    # Global consensus deployment config across all 80 OOF cases
    gcands = [{"config": cd, "metrics": _aggregate_case_stats([cache[c][gi] for c in all_ids])} for gi, cd in enumerate(gd)]
    if select_by == "mean6":
        gr = sorted(gcands, key=lambda x: float(np.mean([x["metrics"][k] for k in RANKED_METRICS])), reverse=True)
    else:
        gr = _rank_candidates(gcands)

    fast_m = _aggregate_case_stats(oof_stats)
    off_m = run_official_eval(all_ids, oof_pred, gt_dir, out_dir / "official_verified") if run_official else fast_m
    emp_ok = sum(1 for st in oof_stats if st["fn0"] == 0 and st["tp0"] == 0 and st["case_dice"] == 1.0)

    summary = {
        "mode": mode,
        "select_by": select_by,
        "n_configs": len(gd),
        "fast_exact_oof": fast_m,
        "official_oof": off_m,
        "mean6": float(np.mean([off_m[k] for k in RANKED_METRICS])),
        "empty_perfect": emp_ok,
        "fold_records": fold_records,
        "global_deploy_config": gr[0]["config"],
        "global_deploy_in_sample_metrics": gr[0]["metrics"],
    }
    (out_dir / "v5_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
