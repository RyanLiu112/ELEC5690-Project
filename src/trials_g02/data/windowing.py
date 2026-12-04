"""Physics-based multi-window CT normalization for venous-phase liver imaging.

Shared identically between training dataset preparation and Docker inference
to guarantee zero train/test preprocessing skew and eliminate cross-vendor
padding (-2048 / -3024 HU) and metal artifact (+13000 HU) outliers.
"""

from __future__ import annotations

from typing import Sequence, Tuple
import numpy as np

# Three clinically motivated CT windows (low_hu, high_hu):
#   Ch0 [-20,  180]: Narrow liver parenchyma window (maximizes hypodense & rim-enhancing lesion contrast)
#   Ch1 [-160, 240]: Standard abdominal soft-tissue window (liver contour, portal veins, adjacent organs)
#   Ch2 [-300, 500]: Wide vascular/anatomical context window (high-attenuation vessels, calcifications, lung/bone border)
DEFAULT_WINDOWS: Tuple[Tuple[float, float], ...] = (
    (-20.0, 180.0),
    (-160.0, 240.0),
    (-300.0, 500.0),
)


def apply_window(volume_hu: np.ndarray, low: float, high: float) -> np.ndarray:
    """Clip a CT volume in Hounsfield Units to [low, high] and scale linearly to [0, 1]."""
    if high <= low:
        raise ValueError(f"Invalid HU window ({low}, {high}): high must exceed low.")
    clipped = np.clip(volume_hu, low, high)
    return ((clipped - low) / (high - low)).astype(np.float32, copy=False)


def apply_multi_window(
    volume_hu: np.ndarray,
    windows: Sequence[Tuple[float, float]] = DEFAULT_WINDOWS,
) -> np.ndarray:
    """Convert a 3D HU volume (D, H, W) or (X, Y, Z) into a multi-channel float32 array (C, ...).

    Returns values strictly in [0.0, 1.0]. Data-independent (zero fold leakage).
    """
    if volume_hu.ndim != 3:
        raise ValueError(f"Expected 3D CT volume, got shape {volume_hu.shape}.")
    channels = [apply_window(volume_hu, lo, hi) for lo, hi in windows]
    return np.stack(channels, axis=0)
