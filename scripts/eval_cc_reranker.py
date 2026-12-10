"""Leak-free Nested-CV 3D component FP reranker & case-level empty-scan gate (100% From-Scratch).

Trains a strongly L2-regularized logistic regression model (pure NumPy/SciPy L-BFGS-B,
zero sklearn dependency, ZERO external data or pretrained weights) on 6-connected candidate
components extracted above `tau_grow` with `peak_prob >= min_seed`. Features span four
modular 100% from-scratch groups:
  1. `prob_morph`: ensemble probability statistics + 3D morphology/anisotropy.
  2. `consensus` (optional `--member-prob-dirs`): inter-model agreement & std.
  3. `hu`        (optional `--ct-dir`): portal-venous HU stats & 3mm ring contrast.
  4. `body_phys` (optional `--ct-dir`): deterministic CT-physics relative body position
     (`HU > -300` body bbox) and surrounding shell tissue composition (air/fat/parenchyma/bone).

All standardization stats, L2 regularization `C`, component keep threshold `tau_keep`,
and optional case-level empty-scan gate `tau_empty` are selected STRICTLY inside the
outer training folds (patient-level CV from `splits_5fold.json`), and final outer OOF
binary `{0, 1}` uint8 masks are scored with unmodified `vendor/trials_eval/evaluate.py`.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import nibabel as nib
import numpy as np
from scipy.ndimage import (
    binary_closing,
    binary_dilation,
    binary_fill_holes,
    find_objects,
    label as cc_label,
)
from scipy.optimize import minimize

from trials_g02.eval.diagnostics import run_diagnostics
from trials_g02.eval.official_eval import run_official_eval
from trials_g02.postprocess.calibrate import load_prob_volume


PROB_MORPH_FEATURES = [
    "peak_prob",
    "p90_prob",
    "mean_prob",
    "std_prob",
    "core_ratio_85",
    "log_prob_mass",
    "log_vol_mm3",
    "z_span_slices",
    "log_z_span_mm",
    "elongation",
    "bbox_fill_ratio",
    "rel_vol_to_largest",
    "rel_peak_to_largest",
    "is_large_case_satellite",
]

CONSENSUS_FEATURES = [
    "frac_models_50",
    "frac_models_25",
    "mean_member_std",
    "min_member_peak",
    "peak_member_spread",
]

HU_FEATURES = [
    "hu_mean_clip",
    "hu_p10_clip",
    "hu_p90_clip",
    "hu_std_clip",
    "hu_ring_contrast",
]

BODY_PHYSICS_FEATURES = [
    "body_rel_x",
    "body_rel_y",
    "body_rel_z",
    "ring_frac_air",
    "ring_frac_fat",
    "ring_frac_parenchyma",
    "ring_frac_bone",
]


@dataclass
class CandidateCC:
    case_id: str
    cc_id: int
    n_vox: int
    bbox: Tuple[slice, slice, slice]
    features: Dict[str, float]
    best_gt_id: int
    best_iou: float
    # Map gt_id -> intersection voxel count (exact, supports multi-overlap edge cases)
    gt_intersections: Dict[int, int]
    is_tp_50: bool
    is_tp_gt0: bool


@dataclass
class CaseRecord:
    case_id: str
    shape: Tuple[int, int, int]
    spacing: Tuple[float, float, float]
    gt_n_lesions: int
    gt_vox: Dict[int, int]
    gt_total_vox: int
    candidates: List[CandidateCC]


def _sigmoid(z: np.ndarray) -> np.ndarray:
    z_c = np.clip(z, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-z_c))


def fit_l2_logreg(
    X: np.ndarray,
    y: np.ndarray,
    sample_weight: np.ndarray,
    C: float,
) -> Tuple[np.ndarray, float]:
    """Fit weighted L2-regularized binary logistic regression via L-BFGS-B."""
    n, d = X.shape
    if n == 0 or np.all(y == y[0]):
        p = float(np.clip(np.mean(y) if n > 0 else 0.5, 1e-4, 1.0 - 1e-4))
        return np.zeros(d, dtype=np.float64), float(np.log(p / (1.0 - p)))

    w_sum = float(np.sum(sample_weight))
    sw = sample_weight / max(w_sum, 1e-12)
    reg = 1.0 / (max(C, 1e-6) * max(n, 1))

    def obj_and_grad(params: np.ndarray) -> Tuple[float, np.ndarray]:
        w = params[:d]
        b = params[d]
        z = np.clip(X @ w + b, -40.0, 40.0)
        # Numerically stable softplus: log(1 + exp(z)) - y*z
        loss_vec = np.maximum(z, 0.0) + np.log1p(np.exp(-np.abs(z))) - y * z
        loss = float(np.dot(sw, loss_vec) + 0.5 * reg * np.dot(w, w))
        diff = sw * (_sigmoid(z) - y)
        gw = X.T @ diff + reg * w
        gb = float(np.sum(diff))
        grad = np.empty(d + 1, dtype=np.float64)
        grad[:d] = gw
        grad[d] = gb
        return loss, grad

    p0 = float(np.clip(np.dot(sw, y), 1e-4, 1.0 - 1e-4))
    init = np.zeros(d + 1, dtype=np.float64)
    init[d] = float(np.log(p0 / (1.0 - p0)))
    res = minimize(obj_and_grad, init, jac=True, method="L-BFGS-B", options={"maxiter": 250})
    return res.x[:d].copy(), float(res.x[d])


def predict_l2_logreg(X: np.ndarray, w: np.ndarray, b: float) -> np.ndarray:
    if X.shape[0] == 0:
        return np.zeros(0, dtype=np.float64)
    return _sigmoid(X @ w + b)


def _pad_slice(s: slice, pad: int, limit: int) -> slice:
    return slice(max(0, s.start - pad), min(limit, s.stop + pad))


def _fast_approx_official_6(
    cases: Sequence[CaseRecord],
    scores_by_case: Dict[str, np.ndarray],
    tau_keep: float,
    tau_empty: float,
) -> Dict[str, float]:
    """Compute TriALS 6 metrics directly from precomputed candidate-vs-GT overlap stats.

    Matches `vendor/trials_eval/evaluate.py` component matching logic closely (6-connected
    components, IoU > 0.5 & IoU > 0 detection precision/recall, per-case whole-mask Dice
    with empty-empty = 1.0 and empty-nonempty = 0.0).
    """
    case_dices: List[float] = []
    det_lesion_dices: List[float] = []
    tp50 = 0
    tp0 = 0
    n_pred_total = 0
    n_gt_total = 0
    gt_hit50_total = 0
    gt_hit0_total = 0

    for cr in cases:
        n_gt_total += cr.gt_n_lesions
        sc = scores_by_case[cr.case_id]
        if len(cr.candidates) == 0 or (tau_empty > 0.0 and float(np.max(sc)) < tau_empty):
            kept: List[CandidateCC] = []
        else:
            kept = [c for c, s in zip(cr.candidates, sc) if s >= tau_keep]

        n_pred_total += len(kept)
        if cr.gt_n_lesions == 0:
            case_dices.append(1.0 if len(kept) == 0 else 0.0)
            continue

        if len(kept) == 0:
            case_dices.append(0.0)
            continue

        pred_vox_sum = 0
        inter_vox_sum = 0
        hit50_gt: set[int] = set()
        hit0_gt: set[int] = set()
        for c in kept:
            pred_vox_sum += c.n_vox
            for gid, iv in c.gt_intersections.items():
                inter_vox_sum += iv
                hit0_gt.add(gid)
                union = c.n_vox + cr.gt_vox[gid] - iv
                iou = iv / union if union > 0 else 0.0
                if iou > 0.5:
                    hit50_gt.add(gid)
            if c.is_tp_gt0:
                tp0 += 1
            if c.is_tp_50:
                tp50 += 1
                gv = cr.gt_vox[c.best_gt_id]
                iv = c.gt_intersections[c.best_gt_id]
                det_lesion_dices.append((2.0 * iv) / (c.n_vox + gv))

        gt_hit50_total += len(hit50_gt)
        gt_hit0_total += len(hit0_gt)
        case_dices.append((2.0 * inter_vox_sum) / (pred_vox_sum + cr.gt_total_vox))

    dice_c = float(np.mean(case_dices)) if case_dices else 0.0
    l_dice = float(np.mean(det_lesion_dices)) if det_lesion_dices else 0.0
    p50 = tp50 / n_pred_total if n_pred_total > 0 else 0.0
    p0 = tp0 / n_pred_total if n_pred_total > 0 else 0.0
    r50 = gt_hit50_total / n_gt_total if n_gt_total > 0 else 0.0
    r0 = gt_hit0_total / n_gt_total if n_gt_total > 0 else 0.0
    mean6 = (dice_c + l_dice + p50 + p0 + r50 + r0) / 6.0
    return {
        "lesion_dice_per_case": dice_c,
        "lesion_dice": l_dice,
        "lesion_precision": p50,
        "lesion_precision_greater_zero": p0,
        "lesion_recall": r50,
        "lesion_recall_greater_zero": r0,
        "mean6": mean6,
    }


def extract_case_candidates(
    case_id: str,
    prob_path: Path,
    gt_path: Path,
    tau_grow: float,
    min_seed: float,
    close_iters: int = 0,
    fill_holes: bool = True,
    member_prob_dirs: Optional[Sequence[Path]] = None,
    ct_dir: Optional[Path] = None,
) -> Tuple[CaseRecord, np.ndarray, Tuple[slice, slice, slice] | None]:
    """Extract 6-connected candidates and modular features for one case.

    Returns (CaseRecord, labeled_subvolume, global_crop_bbox) so outer OOF masks can be
    reconstructed rapidly without reloading full probability volumes.
    """
    gt_img = nib.load(str(gt_path))
    gt = (np.asarray(gt_img.dataobj) > 0).astype(np.uint8)
    spacing = tuple(float(s) for s in gt_img.header.get_zooms()[:3])
    vox_vol = float(spacing[0] * spacing[1] * spacing[2])

    gt_cc, n_gt = cc_label(gt)
    gt_vox: Dict[int, int] = {}
    if n_gt > 0:
        counts = np.bincount(gt_cc.ravel())
        for gid in range(1, n_gt + 1):
            gt_vox[gid] = int(counts[gid])
    gt_total_vox = int(sum(gt_vox.values()))

    prob = load_prob_volume(prob_path)
    if prob.shape != gt.shape:
        raise ValueError(f"{case_id}: prob shape {prob.shape} != gt shape {gt.shape}")

    grow = prob >= tau_grow
    if not np.any(grow):
        rec = CaseRecord(case_id, gt.shape, spacing, n_gt, gt_vox, gt_total_vox, [])
        return rec, np.zeros((0, 0, 0), dtype=np.int32), None

    xs = np.flatnonzero(grow.any(axis=(1, 2)))
    ys = np.flatnonzero(grow.any(axis=(0, 2)))
    zs = np.flatnonzero(grow.any(axis=(0, 1)))
    pad = max(close_iters, 0) + 1
    gbbox = (
        _pad_slice(slice(int(xs[0]), int(xs[-1]) + 1), pad, gt.shape[0]),
        _pad_slice(slice(int(ys[0]), int(ys[-1]) + 1), pad, gt.shape[1]),
        _pad_slice(slice(int(zs[0]), int(zs[-1]) + 1), pad, gt.shape[2]),
    )
    grow_sub = grow[gbbox]
    prob_sub = prob[gbbox].astype(np.float32, copy=False)
    gt_cc_sub = gt_cc[gbbox]

    if close_iters > 0:
        grow_sub = binary_closing(grow_sub, iterations=close_iters)
        if not np.any(grow_sub):
            rec = CaseRecord(case_id, gt.shape, spacing, n_gt, gt_vox, gt_total_vox, [])
            return rec, np.zeros((0, 0, 0), dtype=np.int32), None

    comp, n_comp = cc_label(grow_sub)
    if n_comp == 0:
        rec = CaseRecord(case_id, gt.shape, spacing, n_gt, gt_vox, gt_total_vox, [])
        return rec, np.zeros((0, 0, 0), dtype=np.int32), None

    slices = find_objects(comp)
    kept_ids: List[int] = []
    kept_slcs: List[Tuple[slice, slice, slice]] = []
    for cid, slc in enumerate(slices, start=1):
        if slc is None:
            continue
        m = comp[slc] == cid
        if float(prob_sub[slc][m].max()) >= min_seed:
            if fill_holes and m.shape[0] >= 3 and m.shape[1] >= 3 and m.shape[2] >= 3:
                filled = binary_fill_holes(m)
                if np.any(filled & ~m):
                    comp[slc][filled & (comp[slc] == 0)] = cid
            kept_ids.append(cid)
            kept_slcs.append(slc)

    if not kept_ids:
        rec = CaseRecord(case_id, gt.shape, spacing, n_gt, gt_vox, gt_total_vox, [])
        return rec, np.zeros((0, 0, 0), dtype=np.int32), None

    # Optional lazy loads sliced to expanded bbox
    member_subs: List[np.ndarray] = []
    if member_prob_dirs:
        for md in member_prob_dirs:
            mp = md / f"{case_id}.npz"
            if not mp.exists():
                mp = md / f"{case_id}.nii.gz"
            member_subs.append(load_prob_volume(mp)[gbbox].astype(np.float32, copy=False))

    ct_sub = None
    ct_pad_bbox = None
    body_bounds = None  # ((x0, x1), (y0, y1), (z0, z1)) from deterministic HU > -300 body mask
    if ct_dir is not None:
        cp = ct_dir / f"{case_id}_0000.nii.gz"
        if not cp.exists():
            cp = ct_dir / f"{case_id}.nii.gz"
        if cp.exists():
            ct_img = nib.load(str(cp))
            ring_pad = [max(1, int(np.ceil(3.5 / max(sp, 0.25)))) for sp in spacing]
            ct_pad_bbox = tuple(_pad_slice(gbbox[d], ring_pad[d], gt.shape[d]) for d in range(3))
            ct_sub = np.asarray(ct_img.dataobj[ct_pad_bbox], dtype=np.float32)
            # Fast 4x-strided deterministic patient-body bounds (HU > -300, zero external models!)
            ds = 4 if min(gt.shape) >= 32 else 1
            ct_ds = np.asarray(ct_img.dataobj[::ds, ::ds, ::ds], dtype=np.float32)
            body_ds = ct_ds > -300.0
            if np.any(body_ds):
                bx = np.flatnonzero(body_ds.any(axis=(1, 2)))
                by = np.flatnonzero(body_ds.any(axis=(0, 2)))
                bz = np.flatnonzero(body_ds.any(axis=(0, 1)))
                body_bounds = (
                    (float(bx[0] * ds), float(max(bx[-1] * ds, bx[0] * ds + 1))),
                    (float(by[0] * ds), float(max(by[-1] * ds, by[0] * ds + 1))),
                    (float(bz[0] * ds), float(max(bz[-1] * ds, bz[0] * ds + 1))),
                )
            else:
                body_bounds = ((0.0, float(gt.shape[0])), (0.0, float(gt.shape[1])), (0.0, float(gt.shape[2])))

    raw_cands: List[CandidateCC] = []
    vols: List[float] = []
    peaks: List[float] = []

    for cid, slc in zip(kept_ids, kept_slcs):
        m = comp[slc] == cid
        n_vox = int(m.sum())
        vol_mm3 = n_vox * vox_vol
        pvals = prob_sub[slc][m]
        peak = float(pvals.max())
        p90 = float(np.percentile(pvals, 90))
        pmean = float(pvals.mean())
        pstd = float(pvals.std())
        core85 = float((pvals >= 0.85).sum()) / max(n_vox, 1)
        prob_mass = float(pvals.sum()) * vox_vol

        ext_mm = np.array(
            [(slc[d].stop - slc[d].start) * spacing[d] for d in range(3)], dtype=np.float64
        )
        z_span = int(slc[2].stop - slc[2].start)
        z_span_mm = float(ext_mm[2])
        elong = float(ext_mm.max() / max(ext_mm.min(), 0.5))
        bbox_vox = int(
            (slc[0].stop - slc[0].start)
            * (slc[1].stop - slc[1].start)
            * (slc[2].stop - slc[2].start)
        )
        fill_ratio = float(n_vox / max(bbox_vox, 1))

        feats: Dict[str, float] = {
            "peak_prob": peak,
            "p90_prob": p90,
            "mean_prob": pmean,
            "std_prob": pstd,
            "core_ratio_85": core85,
            "log_prob_mass": float(np.log1p(prob_mass)),
            "log_vol_mm3": float(np.log1p(vol_mm3)),
            "z_span_slices": float(min(z_span, 50)),
            "log_z_span_mm": float(np.log1p(z_span_mm)),
            "elongation": float(min(elong, 15.0)),
            "bbox_fill_ratio": fill_ratio,
        }

        if member_subs:
            m_peaks = np.array([float(ms[slc][m].max()) for ms in member_subs], dtype=np.float64)
            m_stack = np.stack([ms[slc][m] for ms in member_subs], axis=0)
            feats["frac_models_50"] = float(np.mean(m_peaks >= 0.50))
            feats["frac_models_25"] = float(np.mean(m_peaks >= 0.25))
            feats["mean_member_std"] = float(np.mean(np.std(m_stack, axis=0)))
            feats["min_member_peak"] = float(m_peaks.min())
            feats["peak_member_spread"] = float(m_peaks.max() - m_peaks.min())

        if ct_sub is not None and ct_pad_bbox is not None:
            off = [gbbox[d].start - ct_pad_bbox[d].start for d in range(3)]
            rpad = [max(1, int(np.ceil(3.0 / max(sp, 0.25)))) for sp in spacing]
            c_slc = tuple(
                _pad_slice(
                    slice(slc[d].start + off[d], slc[d].stop + off[d]),
                    rpad[d],
                    ct_sub.shape[d],
                )
                for d in range(3)
            )
            ct_raw_patch = ct_sub[c_slc]
            ct_patch = np.clip(ct_raw_patch, -200.0, 350.0)
            m_pad = np.zeros(ct_patch.shape, dtype=bool)
            ins = tuple(
                slice(
                    slc[d].start + off[d] - c_slc[d].start,
                    slc[d].stop + off[d] - c_slc[d].start,
                )
                for d in range(3)
            )
            m_pad[ins] = m
            hu_in = ct_patch[m_pad]
            hu_mean = float(hu_in.mean())
            ring = binary_dilation(m_pad, iterations=2) & ~m_pad
            hu_ring = float(ct_patch[ring].mean()) if np.any(ring) else hu_mean
            feats["hu_mean_clip"] = hu_mean
            feats["hu_p10_clip"] = float(np.percentile(hu_in, 10))
            feats["hu_p90_clip"] = float(np.percentile(hu_in, 90))
            feats["hu_std_clip"] = float(hu_in.std())
            feats["hu_ring_contrast"] = hu_mean - hu_ring

            # Pure deterministic CT-physics context (body relative coordinates + shell tissue bands)
            if body_bounds is not None:
                cx = gbbox[0].start + 0.5 * (slc[0].start + slc[0].stop)
                cy = gbbox[1].start + 0.5 * (slc[1].start + slc[1].stop)
                cz = gbbox[2].start + 0.5 * (slc[2].start + slc[2].stop)
                feats["body_rel_x"] = float(np.clip((cx - body_bounds[0][0]) / max(body_bounds[0][1] - body_bounds[0][0], 1.0), 0.0, 1.0))
                feats["body_rel_y"] = float(np.clip((cy - body_bounds[1][0]) / max(body_bounds[1][1] - body_bounds[1][0], 1.0), 0.0, 1.0))
                feats["body_rel_z"] = float(np.clip((cz - body_bounds[2][0]) / max(body_bounds[2][1] - body_bounds[2][0], 1.0), 0.0, 1.0))
            ring_raw = ct_raw_patch[ring] if np.any(ring) else ct_raw_patch[m_pad]
            feats["ring_frac_air"] = float(np.mean(ring_raw < -400.0))
            feats["ring_frac_fat"] = float(np.mean((ring_raw >= -150.0) & (ring_raw <= -30.0)))
            feats["ring_frac_parenchyma"] = float(np.mean((ring_raw >= 35.0) & (ring_raw <= 140.0)))
            feats["ring_frac_bone"] = float(np.mean(ring_raw > 250.0))

        # GT overlaps
        gvals = gt_cc_sub[slc][m]
        pos = gvals[gvals > 0]
        gt_inter: Dict[int, int] = {}
        best_gid = 0
        best_iou = 0.0
        if pos.size > 0:
            uniq, cnts = np.unique(pos, return_counts=True)
            for gid_raw, iv_raw in zip(uniq, cnts):
                gid = int(gid_raw)
                iv = int(iv_raw)
                gt_inter[gid] = iv
                union = n_vox + gt_vox[gid] - iv
                iou = iv / union if union > 0 else 0.0
                if iou > best_iou:
                    best_iou = iou
                    best_gid = gid

        vols.append(vol_mm3)
        peaks.append(peak)
        raw_cands.append(
            CandidateCC(
                case_id=case_id,
                cc_id=cid,
                n_vox=n_vox,
                bbox=slc,
                features=feats,
                best_gt_id=best_gid,
                best_iou=best_iou,
                gt_intersections=gt_inter,
                is_tp_50=best_iou > 0.5,
                is_tp_gt0=len(gt_inter) > 0,
            )
        )

    max_vol = max(vols)
    max_peak = max(peaks)
    for c, v, pk in zip(raw_cands, vols, peaks):
        rel_v = v / max(max_vol, 1e-6)
        c.features["rel_vol_to_largest"] = float(rel_v)
        c.features["rel_peak_to_largest"] = float(pk / max(max_peak, 1e-6))
        c.features["is_large_case_satellite"] = (
            1.0 if (max_vol >= 50000.0 and rel_v < 0.005) else 0.0
        )

    # Zero out pruned CCs to keep comp compact
    keep_lut = np.zeros(n_comp + 1, dtype=np.int32)
    for new_id, c in enumerate(raw_cands, start=1):
        keep_lut[c.cc_id] = new_id
        c.cc_id = new_id
    comp_clean = keep_lut[comp]
    rec = CaseRecord(case_id, gt.shape, spacing, n_gt, gt_vox, gt_total_vox, raw_cands)
    return rec, comp_clean, gbbox


def _build_matrix(cases: Sequence[CaseRecord], feat_names: Sequence[str]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    rows: List[List[float]] = []
    ys: List[float] = []
    ws: List[float] = []
    for cr in cases:
        for c in cr.candidates:
            rows.append([c.features[f] for f in feat_names])
            ys.append(1.0 if c.is_tp_gt0 else 0.0)
            ws.append(2.0 if c.is_tp_50 else 1.0)
    if not rows:
        return (
            np.zeros((0, len(feat_names)), dtype=np.float64),
            np.zeros(0, dtype=np.float64),
            np.zeros(0, dtype=np.float64),
        )
    return (
        np.asarray(rows, dtype=np.float64),
        np.asarray(ys, dtype=np.float64),
        np.asarray(ws, dtype=np.float64),
    )


def _score_cases(
    cases: Sequence[CaseRecord],
    feat_names: Sequence[str],
    mu: np.ndarray,
    sd: np.ndarray,
    w: np.ndarray,
    b: float,
) -> Dict[str, np.ndarray]:
    out: Dict[str, np.ndarray] = {}
    for cr in cases:
        if not cr.candidates:
            out[cr.case_id] = np.zeros(0, dtype=np.float64)
            continue
        X = np.asarray([[c.features[f] for f in feat_names] for c in cr.candidates], dtype=np.float64)
        Xs = (X - mu) / sd
        out[cr.case_id] = predict_l2_logreg(Xs, w, b)
    return out


def _fit_standardizer(X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    if X.shape[0] == 0:
        return np.zeros(X.shape[1], dtype=np.float64), np.ones(X.shape[1], dtype=np.float64)
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd = np.where(sd < 1e-6, 1.0, sd)
    return mu, sd


def _select_inner_hyperparams(
    train_cases: Sequence[CaseRecord],
    feat_names: Sequence[str],
    c_grid: Sequence[float],
    tau_grid: Sequence[float],
    empty_grid: Sequence[float],
    inner_k: int = 4,
) -> Tuple[float, float, float, float]:
    """Select (C, tau_keep, tau_empty) by inner patient-level CV maximizing mean6."""
    n_tr = len(train_cases)
    k = max(2, min(inner_k, n_tr))
    # Deterministic stratified-by-empty assignment across inner folds
    empties = [cr for cr in train_cases if cr.gt_n_lesions == 0]
    non_empties = [cr for cr in train_cases if cr.gt_n_lesions > 0]
    ordered = empties + non_empties
    inner_folds: List[List[CaseRecord]] = [[] for _ in range(k)]
    for i, cr in enumerate(ordered):
        inner_folds[i % k].append(cr)

    best_score = -1.0
    best_tuple = (0.1, 0.5, 0.0)

    for C in c_grid:
        oof_scores: Dict[str, np.ndarray] = {}
        for f in range(k):
            val_f = inner_folds[f]
            tr_f = [cr for j in range(k) if j != f for cr in inner_folds[j]]
            X_tr, y_tr, w_tr = _build_matrix(tr_f, feat_names)
            mu, sd = _fit_standardizer(X_tr)
            w, b = fit_l2_logreg((X_tr - mu) / sd, y_tr, w_tr, C=C)
            oof_scores.update(_score_cases(val_f, feat_names, mu, sd, w, b))

        for tk in tau_grid:
            for te in empty_grid:
                if te > 0.0 and te < tk:
                    continue
                m = _fast_approx_official_6(train_cases, oof_scores, tk, te)
                if m["mean6"] > best_score:
                    best_score = m["mean6"]
                    best_tuple = (float(C), float(tk), float(te))

    return best_tuple[0], best_tuple[1], best_tuple[2], best_score


def run_nested_reranker(
    case_records: Dict[str, CaseRecord],
    outer_folds: Sequence[Sequence[str]],
    feat_names: Sequence[str],
    use_empty_gate: bool,
    c_grid: Sequence[float] = (0.02, 0.05, 0.1, 0.25, 0.5, 1.0),
    tau_grid: Sequence[float] = tuple(round(0.20 + 0.05 * i, 2) for i in range(14)),
    empty_grid: Sequence[float] = (0.0, 0.45, 0.55, 0.65, 0.75, 0.85),
) -> Tuple[Dict[str, List[int]], Dict[str, object]]:
    """Run strict patient-level outer Nested CV; returns kept cc_ids per case + metadata."""
    e_grid = empty_grid if use_empty_gate else (0.0,)
    kept_by_case: Dict[str, List[int]] = {}
    fold_logs: List[Dict[str, object]] = []

    for fi, val_ids in enumerate(outer_folds):
        val_set = set(val_ids)
        val_cases = [case_records[cid] for cid in val_ids]
        tr_cases = [case_records[cid] for cid in case_records if cid not in val_set]

        C, tk, te, inner_m6 = _select_inner_hyperparams(
            tr_cases, feat_names, c_grid=c_grid, tau_grid=tau_grid, empty_grid=e_grid, inner_k=4
        )
        X_tr, y_tr, w_tr = _build_matrix(tr_cases, feat_names)
        mu, sd = _fit_standardizer(X_tr)
        w, b = fit_l2_logreg((X_tr - mu) / sd, y_tr, w_tr, C=C)
        val_scores = _score_cases(val_cases, feat_names, mu, sd, w, b)

        for cr in val_cases:
            sc = val_scores[cr.case_id]
            if len(cr.candidates) == 0 or (te > 0.0 and float(np.max(sc)) < te):
                kept_by_case[cr.case_id] = []
            else:
                kept_by_case[cr.case_id] = [
                    c.cc_id for c, s in zip(cr.candidates, sc) if s >= tk
                ]

        fold_logs.append(
            {
                "fold": fi,
                "C": C,
                "tau_keep": tk,
                "tau_empty": te,
                "inner_mean6": round(inner_m6, 5),
                "n_val_cases": len(val_cases),
            }
        )

    # Fit deployment model across all cases using median inner hyperparameters
    all_cases = list(case_records.values())
    med_C = float(np.median([fl["C"] for fl in fold_logs]))
    med_tk = float(np.median([fl["tau_keep"] for fl in fold_logs]))
    med_te = float(np.median([fl["tau_empty"] for fl in fold_logs]))
    X_all, y_all, w_all = _build_matrix(all_cases, feat_names)
    mu_all, sd_all = _fit_standardizer(X_all)
    w_all_fit, b_all_fit = fit_l2_logreg((X_all - mu_all) / sd_all, y_all, w_all, C=med_C)
    importance = sorted(
        [{"feature": f, "coef": round(float(coef), 5)} for f, coef in zip(feat_names, w_all_fit)],
        key=lambda d: abs(float(d["coef"])),
        reverse=True,
    )
    meta: Dict[str, object] = {
        "feature_names": list(feat_names),
        "use_empty_gate": use_empty_gate,
        "fold_selections": fold_logs,
        "deployment_model": {
            "C": med_C,
            "tau_keep": med_tk,
            "tau_empty": med_te,
            "mean": [float(v) for v in mu_all],
            "std": [float(v) for v in sd_all],
            "coef": [float(v) for v in w_all_fit],
            "intercept": float(b_all_fit),
        },
        "feature_importance": importance,
    }
    return kept_by_case, meta


def write_oof_masks(
    case_ids: Sequence[str],
    kept_by_case: Dict[str, List[int]],
    comps: Dict[str, np.ndarray],
    gbboxes: Dict[str, Tuple[slice, slice, slice] | None],
    gt_dir: Path,
    pred_dir: Path,
) -> None:
    pred_dir.mkdir(parents=True, exist_ok=True)
    for cid in case_ids:
        gt_img = nib.load(str(gt_dir / f"{cid}.nii.gz"))
        out = np.zeros(gt_img.shape[:3], dtype=np.uint8)
        kept = kept_by_case.get(cid, [])
        gbbox = gbboxes[cid]
        if kept and gbbox is not None:
            comp = comps[cid]
            sub_mask = np.isin(comp, kept).astype(np.uint8)
            out[gbbox] = sub_mask
        hdr = gt_img.header.copy()
        hdr.set_data_dtype(np.uint8)
        nib.save(nib.Nifti1Image(out, gt_img.affine, hdr), str(pred_dir / f"{cid}.nii.gz"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Leak-free Nested-CV 3D CC FP reranker.")
    parser.add_argument("--prob-dir", type=Path, required=True, help="Fused or single-model .npz dir.")
    parser.add_argument("--member-prob-dirs", type=Path, nargs="*", default=None)
    parser.add_argument("--ct-dir", type=Path, default=None, help="Read-only Dataset501/imagesTr for deterministic CT physics & HU stats.")
    parser.add_argument("--gt-dir", type=Path, required=True)
    parser.add_argument("--splits-json", type=Path, required=True)
    parser.add_argument("--fold", type=int, default=None, help="Single fold (omit for full 80-case 5-fold OOF).")
    parser.add_argument("--inner-k", type=int, default=4, help="Outer sub-folds when --fold is specified.")
    parser.add_argument("--tau-grow", type=float, default=0.25)
    parser.add_argument("--min-seed", type=float, default=0.45)
    parser.add_argument("--close-iters", type=int, default=0)
    parser.add_argument("--ablate", action="store_true", help="Run cumulative feature-group ablation.")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    splits = json.loads(args.splits_json.read_text(encoding="utf-8"))
    if args.fold is None:
        outer_folds: List[List[str]] = [list(s["val"]) for s in splits]
        case_ids = [c for f in outer_folds for c in f]
    else:
        case_ids = list(splits[args.fold]["val"])
        k = max(2, min(args.inner_k, len(case_ids)))
        outer_folds = [[] for _ in range(k)]
        for i, cid in enumerate(sorted(case_ids)):
            outer_folds[i % k].append(cid)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    records: Dict[str, CaseRecord] = {}
    comps: Dict[str, np.ndarray] = {}
    gbboxes: Dict[str, Tuple[slice, slice, slice] | None] = {}

    total_cc = 0
    total_tp50 = 0
    total_tp0 = 0
    for idx, cid in enumerate(case_ids, start=1):
        pp = args.prob_dir / f"{cid}.npz"
        if not pp.exists():
            pp = args.prob_dir / f"{cid}.nii.gz"
        rec, comp_clean, gbbox = extract_case_candidates(
            case_id=cid,
            prob_path=pp,
            gt_path=args.gt_dir / f"{cid}.nii.gz",
            tau_grow=args.tau_grow,
            min_seed=args.min_seed,
            close_iters=args.close_iters,
            member_prob_dirs=args.member_prob_dirs,
            ct_dir=args.ct_dir,
        )
        records[cid] = rec
        comps[cid] = comp_clean
        gbboxes[cid] = gbbox
        total_cc += len(rec.candidates)
        total_tp50 += sum(1 for c in rec.candidates if c.is_tp_50)
        total_tp0 += sum(1 for c in rec.candidates if c.is_tp_gt0)
        if idx % 16 == 0 or idx == len(case_ids):
            print(
                f"[Extract] {idx}/{len(case_ids)} cases | cands={total_cc} "
                f"(TP>.5={total_tp50}, TP>0={total_tp0}, FP0={total_cc - total_tp0})",
                flush=True,
            )

    # Determine available 100% from-scratch feature groups
    configs: List[Tuple[str, List[str]]] = []
    cur = list(PROB_MORPH_FEATURES)
    if args.ablate:
        configs.append(("prob_morph", list(cur)))
    if args.member_prob_dirs:
        cur = cur + CONSENSUS_FEATURES
        if args.ablate:
            configs.append(("prob_morph_consensus", list(cur)))
    if args.ct_dir is not None:
        cur_hu = cur + HU_FEATURES
        if args.ablate:
            configs.append(("trackA_all_hu", list(cur_hu)))
        cur = cur_hu + BODY_PHYSICS_FEATURES
        if args.ablate:
            configs.append(("trackA_all_physics", list(cur)))
    if not configs:
        configs.append(("trackA_full", list(cur)))

    summary: Dict[str, Dict[str, float]] = {}
    for tag, fnames in configs:
        for use_eg in (False, True):
            run_name = f"{tag}{'_emptygate' if use_eg else ''}"
            rdir = args.out_dir / run_name
            kept, meta = run_nested_reranker(
                records, outer_folds, feat_names=fnames, use_empty_gate=use_eg
            )
            pdir = rdir / "nested_oof_predictions"
            mdir = rdir / "nested_oof_official_metrics"
            write_oof_masks(case_ids, kept, comps, gbboxes, args.gt_dir, pdir)
            official = run_official_eval(case_ids, pdir, args.gt_dir, mdir)
            run_diagnostics(case_ids, pdir, args.gt_dir, rdir / "diagnostics")
            mean6 = sum(official.values()) / 6.0
            official_row = {**official, "mean6": mean6}
            summary[run_name] = official_row
            meta["official_oof_metrics"] = official_row
            meta["tau_grow"] = args.tau_grow
            meta["min_seed"] = args.min_seed
            meta["close_iters"] = args.close_iters
            (rdir / "reranker_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
            print(
                f"[Reranker | {run_name}] Dice/c={official['lesion_dice_per_case']:.4f} "
                f"LDice={official['lesion_dice']:.4f} P.5={official['lesion_precision']:.4f} "
                f"P0={official['lesion_precision_greater_zero']:.4f} "
                f"R.5={official['lesion_recall']:.4f} R0={official['lesion_recall_greater_zero']:.4f} "
                f"Mean6={mean6:.4f}",
                flush=True,
            )

    (args.out_dir / "reranker_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
