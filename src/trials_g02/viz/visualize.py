"""Publication-ready visualizations for CVPR 2027 report and 5-minute slides.

Generates:
1. Side-by-side 2D axial CT slices (liver window [-20, 180] HU) with GT (green)
   and Baseline vs Proposed contours (red/cyan) for qualitative & error analysis.
2. Clean grouped bar plots for ablation metrics and lesion-size stratified recall.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Optional, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np

from trials_g02.data.windowing import apply_window


def _best_lesion_slice(mask: np.ndarray) -> int:
    """Return axial slice index Z with maximum foreground area (or mid-slice if empty)."""
    per_z = mask.sum(axis=(0, 1))
    return int(np.argmax(per_z)) if per_z.max() > 0 else mask.shape[2] // 2


def plot_case_overlay(
    ct_path: Path,
    gt_path: Path,
    out_path: Path,
    baseline_pred_path: Optional[Path] = None,
    proposed_pred_path: Optional[Path] = None,
    slice_z: Optional[int] = None,
    title: Optional[str] = None,
) -> Path:
    """Save a crisp multi-panel axial figure for report/slide qualitative comparison."""
    ct = np.asarray(nib.load(str(ct_path)).dataobj, dtype=np.float32)
    gt = np.asarray(nib.load(str(gt_path)).dataobj) > 0
    z = slice_z if slice_z is not None else _best_lesion_slice(gt)

    panels = [("Venous CT (Liver Window)", None)]
    panels.append(("Ground Truth", gt))
    if baseline_pred_path is not None:
        panels.append(("Baseline Pred", np.asarray(nib.load(str(baseline_pred_path)).dataobj) > 0))
    if proposed_pred_path is not None:
        panels.append(("Proposed Pred", np.asarray(nib.load(str(proposed_pred_path)).dataobj) > 0))

    ct_win = apply_window(ct[:, :, z], -20.0, 180.0)
    fig, axes = plt.subplots(1, len(panels), figsize=(3.6 * len(panels), 3.6), dpi=200)
    if len(panels) == 1:
        axes = [axes]

    for ax, (label, mask) in zip(axes, panels):
        ax.imshow(np.rot90(ct_win), cmap="gray", vmin=0.0, vmax=1.0)
        if mask is not None:
            sl = np.rot90(mask[:, :, z].astype(np.float32))
            if np.any(sl > 0):
                color = "#00E676" if label == "Ground Truth" else ("#FF5252" if "Baseline" in label else "#00B0FF")
                ax.contour(sl, levels=[0.5], colors=[color], linewidths=1.2)
            # Also overlay GT contour in green on prediction panels for direct visual TP/FP/FN inspection
            if "Pred" in label and np.any(gt[:, :, z]):
                ax.contour(np.rot90(gt[:, :, z].astype(np.float32)), levels=[0.5], colors=["#00E676"], linewidths=0.9, linestyles="--")
        ax.set_title(label, fontsize=10, fontweight="bold")
        ax.axis("off")

    if title:
        fig.suptitle(f"{title} (z={z})", fontsize=11, y=0.98)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_path), bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_ablation_bars(
    method_metrics: Dict[str, Dict[str, float]],
    metrics: Sequence[str],
    out_path: Path,
    title: str = "Ablation Comparison on Official TriALS Metrics",
) -> Path:
    """Save a clean grouped bar chart comparing candidate methods across selected metrics."""
    methods = list(method_metrics.keys())
    x = np.arange(len(metrics))
    width = 0.8 / max(len(methods), 1)

    fig, ax = plt.subplots(figsize=(max(7.5, 1.4 * len(metrics)), 4.2), dpi=200)
    for i, name in enumerate(methods):
        vals = [method_metrics[name].get(m, 0.0) for m in metrics]
        offset = (i - (len(methods) - 1) / 2.0) * width
        bars = ax.bar(x + offset, vals, width, label=name)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2.0, v + 0.01, f"{v:.2f}", ha="center", va="bottom", fontsize=7)

    ax.set_xticks(x)
    ax.set_xticklabels([m.replace("lesion_", "").replace("_greater_zero", " (>0)") for m in metrics], rotation=18, ha="right")
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title(title, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(frameon=False, ncol=min(len(methods), 3), loc="upper center", bbox_to_anchor=(0.5, -0.22))
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_path), bbox_inches="tight")
    plt.close(fig)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate qualitative CT/mask overlay figure.")
    parser.add_argument("--ct", type=Path, required=True)
    parser.add_argument("--gt", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, default=None)
    parser.add_argument("--proposed", type=Path, default=None)
    parser.add_argument("--slice-z", type=int, default=None)
    parser.add_argument("--title", type=str, default=None)
    args = parser.parse_args()

    plot_case_overlay(args.ct, args.gt, args.out, args.baseline, args.proposed, args.slice_z, args.title)
    print(f"Saved overlay to {args.out}")


if __name__ == "__main__":
    main()
