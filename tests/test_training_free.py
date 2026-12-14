"""Deterministic unit tests verifying training_free.py (HU tissue gate, soft anatomy, and v4 hysteresis)."""
from __future__ import annotations

import numpy as np

from trials_g02.postprocess.hysteresis import HysteresisConfig, hysteresis_postprocess
from trials_g02.postprocess.training_free import (
    AnatHysteresisConfig,
    SoftAnatomyConfig,
    anat_hysteresis_postprocess,
    modulate_prob_volume,
)


def test_v4_matches_v3_bit_for_bit_when_extensions_disabled() -> None:
    rng = np.random.default_rng(7)
    prob = rng.uniform(0.0, 0.2, size=(24, 24, 16)).astype(np.float32)
    # Two valid lesions + one tiny speckle
    prob[4:10, 4:10, 3:8] = 0.82
    prob[14:19, 13:18, 8:12] = 0.70
    prob[20:22, 20:22, 13:14] = 0.65

    cfg3 = HysteresisConfig(
        tau_seed=0.60, tau_grow=0.15, min_z_span=1, min_volume_mm3=20.0,
        fill_holes=True, high_conf_rescue=1.01, close_iters=1, min_rel_vol_ratio=0.003,
    )
    cfg4 = AnatHysteresisConfig(
        tau_seed=0.60, tau_grow=0.15, min_z_span=1, min_volume_mm3=20.0,
        fill_holes=True, high_conf_rescue=1.01, close_iters=1, min_rel_vol_ratio=0.003,
    )
    m3 = hysteresis_postprocess(prob, spacing=(1.0, 1.0, 1.0), config=cfg3, z_axis=2)
    m4 = anat_hysteresis_postprocess(prob, spacing=(1.0, 1.0, 1.0), config=cfg4, z_axis=2, liver_dist_mm=None)
    assert m4.dtype == np.uint8
    assert np.array_equal(m3, m4)


def test_hu_tissue_gate_suppresses_air_and_bone_only() -> None:
    prob = np.full((10, 10, 10), 0.8, dtype=np.float32)
    ct = np.full((10, 10, 10), 60.0, dtype=np.float32)  # normal liver HU
    ct[0:2, :, :] = -900.0  # lung/air
    ct[8:10, :, :] = 900.0  # bone/metal
    cfg = SoftAnatomyConfig(use_hu_tissue_gate=True, hu_min=-150.0, hu_max=350.0, hu_out_factor=0.05)
    p_mod, _ = modulate_prob_volume(prob, cfg, ct_hu=ct)
    assert np.allclose(p_mod[3:7], 0.8)
    assert np.allclose(p_mod[0:2], 0.04)
    assert np.allclose(p_mod[8:10], 0.04)


def test_spatially_adaptive_intra_rescue_and_extra_penalty() -> None:
    prob = np.zeros((24, 24, 16), dtype=np.float32)
    # Small 36-voxel intra-hepatic lesion (below global V_min=80 but confident 0.85, 2+ slices)
    prob[3:6, 3:6, 3:7] = 0.85
    # Medium 120-voxel extra-hepatic FP (peak 0.72, distance 25mm from liver)
    prob[15:20, 15:20, 8:13] = 0.72

    dist_mm = np.full((24, 24, 16), 25.0, dtype=np.float32)
    dist_mm[0:10, 0:10, 0:10] = 0.0  # liver zone

    cfg = AnatHysteresisConfig(
        tau_seed=0.60, tau_grow=0.15, min_z_span=1, min_volume_mm3=80.0,
        close_iters=0, intra_rescue_prob=0.78, intra_min_vol_mm3=18.0, intra_min_z_span=2,
        extra_dist_mm=12.0, extra_seed_delta=0.20, extra_min_vol_mm3=300.0,
    )
    out = anat_hysteresis_postprocess(prob, spacing=(1.0, 1.0, 1.0), config=cfg, z_axis=2, liver_dist_mm=dist_mm)
    # Intra-hepatic small lesion MUST be rescued; extra-hepatic FP MUST be suppressed!
    assert out[4, 4, 4] == 1
    assert out[17, 17, 10] == 0


def test_case_empty_peak_gate_clears_weak_case() -> None:
    prob = np.zeros((16, 16, 16), dtype=np.float32)
    prob[4:10, 4:10, 4:10] = 0.65
    cfg = AnatHysteresisConfig(tau_seed=0.60, tau_grow=0.15, min_volume_mm3=10.0, close_iters=0, case_empty_peak_gate=0.75)
    out = anat_hysteresis_postprocess(prob, spacing=(1.0, 1.0, 1.0), config=cfg, z_axis=2)
    assert out.sum() == 0
