"""Generate publication-ready CVPR 2027 figures (PDF + 300-DPI PNG) from verified pure from-scratch artifacts."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = REPO_ROOT / "artifacts"
OUT_DIR = REPO_ROOT / "report" / "fig"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Clean CVPR / MICCAI styling (colorblind-safe Okabe-Ito inspired palette)
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "axes.titlesize": 9.4,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.4,
    "xtick.labelsize": 7.6,
    "ytick.labelsize": 7.6,
    "legend.fontsize": 7.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.26,
    "grid.linestyle": "--",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

BLUE = "#2563EB"
NAVY = "#1E3A8A"
TEAL = "#0D9488"
ORANGE = "#EA580C"
AMBER = "#D97706"
RED = "#DC2626"
PURPLE = "#7C3AED"
GREEN = "#059669"
SLATE = "#475569"
DARK = "#0F172A"


def _save(fig: plt.Figure, stem: str) -> None:
    fig.savefig(OUT_DIR / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.06)
    fig.savefig(OUT_DIR / f"{stem}.png", dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print(f"  [OK] Saved {OUT_DIR / stem}.{{pdf,png}}")


def make_fig1_pipeline() -> None:
    """Clean 2-column teaser schematic of the 100% pure from-scratch TriALS Task 1 framework."""
    fig, ax = plt.subplots(figsize=(11.4, 3.6))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 33)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc="#EFF6FF", ec=BLUE, title_c=NAVY, lw=1.35):
        p = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.22,rounding_size=0.85",
            facecolor=fc, edgecolor=ec, linewidth=lw,
        )
        ax.add_patch(p)
        hy = y + h - 2.65
        ax.plot([x + 0.35, x + w - 0.35], [hy, hy], color=ec, lw=0.65, alpha=0.45)
        ax.text(x + w / 2, y + h - 1.32, title, ha="center", va="center",
                fontsize=6.6, fontweight="bold", color=title_c)
        ax.text(x + w / 2, y + (h - 2.65) / 2, body, ha="center", va="center",
                fontsize=5.8, color="#1E293B", linespacing=1.34)

    def arrow(x1, y1, x2, y2, c=SLATE, lw=1.25):
        a = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>,head_length=4.2,head_width=2.4",
                            color=c, linewidth=lw, mutation_scale=1.0)
        ax.add_patch(a)

    # Banner
    ax.text(
        50, 31.4,
        "100% Pure From-Scratch Two-Stage 3D Framework for TriALS Task 1 (Zero External Data / Zero Pretrained Weights)",
        ha="center", va="center", fontsize=8.0, fontweight="bold", color=DARK,
    )

    # Stage 1: Input
    box(
        0.6, 8.8, 12.2, 14.8, "1. Venous CT",
        "80 Public Scans\n512×512×Z (LPS)\n\nEgypt: 60 (623 sl.)\nChina: 20 (271 sl.)\n6 empty scans\n183 GT lesions",
        fc="#F1F5F9", ec=SLATE, title_c=DARK,
    )

    # Stage 2: Dual Representation
    box(
        15.6, 17.5, 16.4, 11.4, "2a. Raw HU Stream",
        "Dataset501 (1-ch)\nCTNormalization\n(foreground z-score)\nStrong OOD HU stability\n& Global-FOV 3d_lowres",
        fc="#EFF6FF", ec=BLUE, title_c=NAVY,
    )
    box(
        15.6, 3.8, 16.4, 11.4, "2b. Multi-Window + OOD",
        "Dataset502 (3-ch, noNorm)\n[-20, 180] Liver narrow\n[-160, 240] Soft tissue\n[-300, 500] Broad portal\n+ CT Physics OOD Aug",
        fc="#F0FDFA", ec=TEAL, title_c="#115E59",
    )

    # Stage 3: Multi-Scale Backbones + Instance-Aware Loss
    box(
        34.8, 17.5, 20.6, 11.4, "3a. Multi-Scale Backbones",
        "ResEnc-L (500ep): 192³ & 224×160×192\n  (3.3–3.4× 3D FOV vs 128³)\nResEnc-M (250ep): 128³ diversity\nGlobal-FOV 3d_lowres (C1): whole-\n  abdomen context (#1 raw precision)",
        fc="#EEF2FF", ec=NAVY, title_c=NAVY,
    )
    box(
        34.8, 3.8, 20.6, 11.4, "3b. Instance-Aware Training",
        "Dust-filtered (<10 mm³) Inv-√Vol\n  patch sampling (zero runtime overhead)\nROI-Scoped Convex Blob Loss:\n  (1−w)·L_global + w·L_local_shell\n  (w=0.25 Raw HU, w=0.50 Multi-Window)",
        fc="#FFF7ED", ec=ORANGE, title_c="#9A3412",
    )

    ax.plot([45.1, 45.1], [15.5, 17.2], linestyle=":", color=ORANGE, lw=1.4)

    # Stage 4: Consensus Fusion
    box(
        58.2, 8.8, 13.8, 14.8, "4. Consensus Fusion",
        "Cross-Representation\n& Multi-Scale 3D\nSoftmax Volumes\n\n• Champion 3-model:\n  L500-Raw + L500-MW\n  + M3 (arith mean)\n• Multi-FOV + LowRes\n  (6/6 empty; P.5=0.664)",
        fc="#FAF5FF", ec=PURPLE, title_c="#5B21B6",
    )

    # Stage 5: Zero-Pretrained Training-Free HU Gate + Hysteresis
    box(
        74.7, 8.8, 14.3, 14.8, "5. Training-Free Gate",
        "Zero External Weights\nStrict 5-Fold Nested CV\n\n• Weighted 0.35/0.45/0.20\n• CT-Physics HU [-150,350]\n  (0.05× outlier gate)\n• τ_seed=0.70, τ_grow=0.15\n• V_min=60, 1-vox close",
        fc="#FEF2F2", ec=RED, title_c="#991B1B",
    )

    # Stage 6: Output
    box(
        91.6, 8.8, 7.8, 14.8, "6. Output",
        "Strict\nBinary\n{0, 1}\nuint8\n\nUnmodified\nOfficial\nevaluate.py",
        fc="#ECFDF5", ec=GREEN, title_c="#065F46",
    )

    # Arrows
    arrow(13.1, 18.2, 15.3, 22.8, BLUE)
    arrow(13.1, 13.8, 15.3, 9.5, TEAL)
    arrow(32.3, 23.2, 34.5, 23.2, NAVY)
    arrow(32.3, 9.5, 34.5, 9.5, ORANGE)
    arrow(32.3, 21.0, 34.5, 11.8, SLATE, lw=0.85)
    arrow(32.3, 11.8, 34.5, 21.0, SLATE, lw=0.85)
    arrow(55.7, 22.8, 57.9, 18.2, PURPLE)
    arrow(55.7, 9.5, 57.9, 13.8, PURPLE)
    arrow(72.3, 16.2, 74.4, 16.2, RED)
    arrow(89.3, 16.2, 91.3, 16.2, GREEN)

    # Bottom gain callout strip
    strip = FancyBboxPatch((0.6, 0.45), 98.8, 2.2, boxstyle="round,pad=0.08,rounding_size=0.45",
                           facecolor=DARK, edgecolor="none")
    ax.add_patch(strip)
    ax.text(
        50, 1.55,
        "100% Zero-Pretrained 80-Case OOF (vs B1 raw 0.4919):  Stage-1 Champ3 0.6546 (+16.3%)  |  + Training-Free Weighted+HU: Mean6 0.6571 (+16.5%) · Prec>.5 0.6250 · Prec>0 0.8088 · LesDice 0.8180  |  LOCO: 25.7×",
        ha="center", va="center", fontsize=4.7, color="white", fontweight="bold",
    )

    _save(fig, "fig1_pipeline")


def make_fig2_dataset_audit() -> None:
    """Plot real 80-case TriALS lesion volume shift & axial Z-depth FOV shift."""
    inst_rows = list(csv.DictReader(open(ARTIFACTS / "lesion_instances.csv")))
    man_rows = list(csv.DictReader(open(ARTIFACTS / "dataset_manifest.csv")))

    eg_v = np.array([float(r["volume_mm3"]) for r in inst_rows if r["center"] == "egypt"])
    cn_v = np.array([float(r["volume_mm3"]) for r in inst_rows if r["center"] == "china"])

    eg_z = np.array([int(r["shape_z"]) for r in man_rows if r["center"] == "egypt"])
    cn_z = np.array([int(r["shape_z"]) for r in man_rows if r["center"] == "china"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.6, 2.95))

    bins = np.linspace(-0.6, 6.7, 26)
    ax1.hist(np.log10(eg_v), bins=bins, alpha=0.66, color=BLUE, label=f"Egypt (n={len(eg_v)}, med=1.22k mm³)")
    ax1.hist(np.log10(cn_v), bins=bins, alpha=0.74, color=ORANGE, label=f"China (n={len(cn_v)}, med=27.4k mm³)")
    ax1.axvline(np.log10(10.0), color=RED, linestyle="--", lw=1.25, label="Dust filter (10 mm³; 7 China frags)")
    ax1.axvline(np.log10(1532.17), color=DARK, linestyle=":", lw=1.15, label="Global median (1,532 mm³)")
    ax1.set_xticks([0, 1, 2, 3, 4, 5, 6])
    ax1.set_xticklabels(["1", "10", "10²", "10³", "10⁴", "10⁵", "10⁶"])
    ax1.set_ylim(0, 39)
    ax1.set_xlabel("6-Connected Lesion Volume (mm³, log scale)")
    ax1.set_ylabel("Lesion Instance Count")
    ax1.set_title("(a) Lesion Volume Shift (22× Median Gap)")
    ax1.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.93, fontsize=6.4)

    zbins = np.linspace(150, 850, 20)
    ax2.hist(eg_z, bins=zbins, alpha=0.66, color=BLUE, label=f"Egypt (n=60, med={int(np.median(eg_z))} sl.; 6 empty)")
    ax2.hist(cn_z, bins=zbins, alpha=0.74, color=ORANGE, label=f"China (n=20, med={int(np.median(cn_z))} sl.; 0 empty)")
    ax2.axvline(np.median(eg_z), color=NAVY, linestyle="--", lw=1.2)
    ax2.axvline(np.median(cn_z), color="#9A3412", linestyle="--", lw=1.2)
    ax2.annotate("2.3× Z-FOV\nshift", xy=(447, 11.4), ha="center", fontsize=7.4, fontweight="bold", color=DARK)
    ax2.annotate("", xy=(271, 10.4), xytext=(623, 10.4),
                 arrowprops=dict(arrowstyle="<->", color=DARK, lw=1.15))
    ax2.set_ylim(0, 21.5)
    ax2.set_xlabel("Axial Scan Depth (Number of Z Slices)")
    ax2.set_ylabel("Patient Scan Count")
    ax2.set_title("(b) Cross-Center Axial FOV Disparity")
    ax2.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.93, fontsize=6.4)

    fig.tight_layout(w_pad=2.4)
    _save(fig, "fig2_dataset_audit")


def make_fig3_ablation_ladder() -> None:
    """Two-panel progression: (a) Full 80-case 5-fold CV trajectory; (b) Fold-0 controlled ablations."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 3.45), gridspec_kw={"width_ratios": [1.45, 1.0]})

    # Panel (a): Full 80-case 5-fold nested OOF progression (unmodified evaluate.py)
    labels_80 = [
        "B1\nraw",
        "B1\n+v3",
        "M3\n+v3",
        "L-Raw\n250+v3",
        "L-MW\n250+v3",
        "LowRes\nC1+v3",
        "L-Raw\n500+v3",
        "ENS 2m\n500+v3",
        "ENS 4m\nMFOV+v3",
        "ENS 3m\nChamp",
    ]
    dice_80 = [0.5174, 0.5355, 0.5548, 0.5855, 0.5994, 0.5801, 0.6006, 0.6132, 0.6305, 0.6408]
    p5_80   = [0.2005, 0.4083, 0.4368, 0.4969, 0.4944, 0.5755, 0.5667, 0.6187, 0.6103, 0.6069]
    r5_80   = [0.4754, 0.4863, 0.4536, 0.4426, 0.4809, 0.4372, 0.4645, 0.4699, 0.4536, 0.4809]
    m6_80   = [0.4919, 0.5677, 0.5862, 0.6199, 0.6213, 0.6355, 0.6423, 0.6515, 0.6475, 0.6546]

    x = np.arange(len(labels_80))
    w = 0.24
    ax1.bar(x - w, dice_80, w, label="Dice / case", color=BLUE)
    ax1.bar(x,     p5_80,   w, label="Precision (IoU>0.5)", color=TEAL)
    ax1.bar(x + w, r5_80,   w, label="Recall (IoU>0.5)", color=ORANGE)
    ax1.plot(x, m6_80, "o-", color=DARK, lw=1.85, markersize=4.8, label="Mean of 6 Metrics", zorder=5)

    for xi, mv in zip(x, m6_80):
        dy = 0.022 if xi != 8 else 0.036
        ax1.text(xi, mv + dy, f"{mv:.3f}", ha="center", va="bottom", fontsize=6.1, fontweight="bold", color=DARK)

    # Highlight champion bar
    ax1.axvspan(8.55, 9.45, color="#FEF3C7", alpha=0.55, zorder=0)
    ax1.axvline(6.5, color=SLATE, linestyle=":", lw=1.0)
    ax1.text(3.0, 0.752, "Single Models (5-Fold Pooled OOF)", ha="center", fontsize=6.8, color=SLATE, fontweight="bold")
    ax1.text(8.0, 0.752, "Ensembles", ha="center", fontsize=6.8, color=SLATE, fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels_80, fontsize=6.45)
    ax1.set_ylim(0.0, 0.795)
    ax1.set_ylabel("Official Score (0–1, Higher is Better)")
    ax1.set_title("(a) Full 80-Case 5-Fold Pure From-Scratch Progression")

    # Panel (b): Fold-0 controlled single-factor & negative architectural screening (250ep)
    f0_labels = [
        "B0 PlainConv\n(raw)",
        "B1 ResEnc-M\n(raw)",
        "M3 +Blob\n(+v2)",
        "L-Raw b025\n(+v2)",
        "L-MW b05\n(+v2)",
        "C1 LowRes\n(+v3)",
        "TopK-10%\n(Neg., +v3)",
        "ResEnc-XL\n(Neg., +v3)",
        "5m ENS\n(+v3)",
    ]
    f0_m6 = [0.4496, 0.4775, 0.5737, 0.6374, 0.6348, 0.6047, 0.5773, 0.5853, 0.6837]
    f0_cols = [SLATE, BLUE, BLUE, TEAL, TEAL, GREEN, RED, RED, PURPLE]

    y = np.arange(len(f0_labels))[::-1]
    bars = ax2.barh(y, f0_m6, height=0.64, color=f0_cols, alpha=0.88, edgecolor="white", linewidth=0.5)
    for yi, val in zip(y, f0_m6):
        ax2.text(val + 0.008, yi, f"{val:.4f}", va="center", ha="left", fontsize=6.4, fontweight="bold", color=DARK)

    ax2.axvline(0.6374, color=TEAL, linestyle="--", lw=0.95, alpha=0.7)
    ax2.set_yticks(y)
    ax2.set_yticklabels(f0_labels, fontsize=6.5)
    ax2.set_xlim(0.38, 0.765)
    ax2.set_xlabel("Fold-0 Official 6-Metric Mean (250 ep)")
    ax2.set_title("(b) Fold-0 Controlled & Negative Ablations")

    handles, leg_labels = ax1.get_legend_handles_labels()
    fig.legend(handles, leg_labels, loc="lower center", bbox_to_anchor=(0.31, -0.055),
               ncol=4, frameon=True, facecolor="white", framealpha=0.95, fontsize=7.0)
    fig.tight_layout(rect=[0, 0.04, 1, 1], w_pad=2.1)
    _save(fig, "fig3_ablation_ladder")


def make_fig4_pr_pareto() -> None:
    """Precision-Recall frontier across all 74 verified 80-case 5-fold pure from-scratch runs."""
    rows = [r for r in csv.DictReader(open(ARTIFACTS / "experiment_log.csv")) if r["scope"] == "cv5_80case_oof"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.45))

    # Subtle iso-F1 reference curves
    r_grid = np.linspace(0.34, 0.78, 200)
    for f1 in [0.40, 0.50, 0.60, 0.70]:
        p_curve = (f1 * r_grid) / np.maximum(2 * r_grid - f1, 1e-6)
        mask = (p_curve > 0.08) & (p_curve < 0.92) & (2 * r_grid > f1)
        ax1.plot(r_grid[mask], p_curve[mask], color="#CBD5E1", lw=0.8, linestyle=":", zorder=1)
        ax2.plot(r_grid[mask], p_curve[mask], color="#CBD5E1", lw=0.8, linestyle=":", zorder=1)

    for r in rows:
        eid = r["exp_id"]
        p5, r5 = float(r["lesion_precision"]), float(r["lesion_recall"])
        p0, r0 = float(r["lesion_precision_greater_zero"]), float(r["lesion_recall_greater_zero"])

        is_ens = eid.startswith("ENS_")
        is_lowres = ("LowRes" in eid) or ("C1_" in eid)
        is_500 = "500" in eid

        if "cc_reranker" in eid:
            mk, sz = "D", 34
        elif "calibrated_v3" in eid:
            mk, sz = "s", 44
        elif "calibrated_v2" in eid:
            mk, sz = "^", 38
        else:
            mk, sz = "o", 32

        if eid.startswith("ENS_OOF_M5Lraw500_M5Lmw500_M3/calibrated_v3"):
            c, mk, sz = RED, "*", 135
        elif is_lowres:
            c = GREEN
        elif is_ens and is_500:
            c = ORANGE
        elif is_ens:
            c = PURPLE
        else:
            c = BLUE

        ax1.scatter(r5, p5, c=c, marker=mk, s=sz, alpha=0.88, edgecolors="white", linewidths=0.45, zorder=4)
        ax2.scatter(r0, p0, c=c, marker=mk, s=sz, alpha=0.88, edgecolors="white", linewidths=0.45, zorder=4)

    ann50 = [
        ("B1 raw (0.201)", 0.4754, 0.2005, (14, -4)),
        ("C1 LowRes raw", 0.4044, 0.3737, (-48, -22)),
        ("C1 LowRes+v3", 0.4372, 0.5755, (-68, -14)),
        ("L-Raw 500+v3", 0.4645, 0.5667, (-82, -32)),
        ("B1 + CC Rerank\n(P.5=0.750)", 0.3770, 0.7500, (12, -8)),
        ("Multi-FOV hyb+v3\n(P.5=0.664, 3.31×!)", 0.4536, 0.6640, (14, 10)),
        ("Champion 3m 500ep\n(Mean6=0.655!)", 0.4809, 0.6069, (18, -8)),
    ]
    lbl_bbox = dict(boxstyle="round,pad=0.18", fc="white", ec="#E2E8F0", lw=0.45, alpha=0.90)
    for txt, rx, py, off in ann50:
        ax1.annotate(
            txt, (rx, py), xytext=off, textcoords="offset points",
            fontsize=5.85, fontweight="bold", color=DARK, bbox=lbl_bbox, zorder=6,
            arrowprops=dict(arrowstyle="-", color="#64748B", lw=0.7, shrinkA=0, shrinkB=2.5),
        )

    ann0 = [
        ("B1 raw", 0.6721, 0.2834, (-28, -18)),
        ("C1 LowRes raw", 0.6503, 0.6010, (10, -4)),
        ("B1 + CC Rerank\n(P0=0.870)", 0.4372, 0.8696, (10, -8)),
        ("L-Raw + CC Rerank\n(P0=0.824, 6/6 emp)", 0.5355, 0.8235, (12, 8)),
        ("Multi-FOV hyb+v3\n(P0=0.800)", 0.5464, 0.8000, (-66, -34)),
        ("Champion 3m\n(P0=0.772)", 0.6120, 0.7724, (28, 16)),
    ]
    for txt, rx, py, off in ann0:
        ax2.annotate(
            txt, (rx, py), xytext=off, textcoords="offset points",
            fontsize=5.85, fontweight="bold", color=DARK, bbox=lbl_bbox, zorder=6,
            arrowprops=dict(arrowstyle="-", color="#64748B", lw=0.7, shrinkA=0, shrinkB=2.5),
        )

    handles = [
        plt.Line2D([0], [0], marker="*", color="w", markerfacecolor=RED, label="Champion 3m 500ep (+v3)", markersize=9.5),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=GREEN, label="Global-FOV LowRes / Multi-FOV", markersize=6.2),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=ORANGE, label="500ep Ensembles", markersize=6.2),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=PURPLE, label="250ep Ensembles", markersize=6.2),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=BLUE, label="Single Models", markersize=6.2),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=SLATE, label="Raw argmax", markersize=5.6),
        plt.Line2D([0], [0], marker="s", color="w", markerfacecolor=SLATE, label="Nested Hyst v3", markersize=5.6),
        plt.Line2D([0], [0], marker="D", color="w", markerfacecolor=SLATE, label="L2 CC Reranker", markersize=5.4),
    ]

    ax1.set_xlabel("80-Case Lesion Recall (IoU > 0.5)")
    ax1.set_ylabel("80-Case Lesion Precision (IoU > 0.5)")
    ax1.set_title("(a) Strict Detection Frontier (74 80-Case Runs)")
    ax1.set_xlim(0.355, 0.562)
    ax1.set_ylim(0.11, 0.81)

    ax2.set_xlabel("80-Case Lesion Recall (IoU > 0)")
    ax2.set_ylabel("80-Case Lesion Precision (IoU > 0)")
    ax2.set_title("(b) Any-Overlap Frontier (74 80-Case Runs)")
    ax2.set_xlim(0.41, 0.775)
    ax2.set_ylim(0.18, 0.94)

    fig.legend(handles=handles, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.075),
               frameon=True, facecolor="white", framealpha=0.96, fontsize=6.75)
    fig.tight_layout(rect=[0, 0.055, 1, 1], w_pad=2.3)
    _save(fig, "fig4_pr_pareto")


def make_fig5_fp_and_size() -> None:
    """Two-panel diagnostic analysis: (a) Fold-0 Raw FP anatomy; (b) 80-Case center-stratified gains."""
    models = ["B0", "B1", "M1", "M2b", "M3", "M3_add", "M5L_add", "M5L_raw", "B2_L"]
    sat   = np.array([1,  0,  1,  2,  1,  6,  3,  1,  2])
    peri  = np.array([11, 16, 10, 12, 13, 16, 11, 10, 7])
    near  = np.array([30, 26, 17, 23, 34, 33, 16, 16, 8])
    dist  = np.array([16, 16, 13, 10, 14, 14, 18, 5,  9])
    empty = np.array([4,  6,  5,  2,  3,  9,  2,  2,  0])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.8, 3.15), gridspec_kw={"width_ratios": [1.18, 1.05]})
    x = np.arange(len(models))
    ax1.bar(x, sat, label="Satellite (<5 mm)", color="#0EA5E9")
    ax1.bar(x, peri, bottom=sat, label="Perilesional (5–30 mm)", color=TEAL)
    ax1.bar(x, near, bottom=sat + peri, label="Nearby (30–100 mm)", color=AMBER)
    ax1.bar(x, dist, bottom=sat + peri + near, label="Distant (≥100 mm, extra-hep.)", color=RED)
    ax1.bar(x, empty, bottom=sat + peri + near + dist, label="Empty case (TriALS-29)", color=DARK)

    totals = sat + peri + near + dist + empty
    for xi, tot, emp in zip(x, totals, empty):
        tag = f"{tot}\n(0 emp)" if emp == 0 else f"{tot}"
        ax1.text(xi, tot + 1.4, tag, ha="center", va="bottom", fontsize=6.1,
                 fontweight="bold", color=(GREEN if emp == 0 else DARK))

    ax1.set_xticks(x)
    ax1.set_xticklabels(models, rotation=22, ha="right", fontsize=6.9)
    ax1.set_ylabel("Pure False-Positive Components (IoU = 0)")
    ax1.set_ylim(0, 118)
    ax1.set_title("(a) Fold-0 Raw FP Distance Anatomy (p ≥ 0.50)")
    ax1.legend(loc="upper right", ncol=2, fontsize=5.65, frameon=True, facecolor="white", framealpha=0.95)

    # Panel (b): 80-Case China (n=20) vs Egypt (n=60) Stratified Dice/c & Precision>.5
    c_labels = ["B1\nraw", "M3\n+v3", "L-Raw\n250+v3", "L-MW\n250+v3", "MFOV 4m\n(6/6 emp)", "Champ 3m\n500+v3"]
    cn_dice = [0.7494, 0.7592, 0.7627, 0.7525, 0.7764, 0.8136]
    eg_dice = [0.4400, 0.4866, 0.5264, 0.5484, 0.5819, 0.5832]
    cn_p5   = [0.1518, 0.3846, 0.4706, 0.3902, 0.5484, 0.5455]
    eg_p5   = [0.2143, 0.4768, 0.5659, 0.5766, 0.6952, 0.6696]

    xc = np.arange(len(c_labels))
    wb = 0.20
    ax2.bar(xc - 1.5 * wb, cn_dice, wb, label="China Dice/c (n=20)", color=ORANGE)
    ax2.bar(xc - 0.5 * wb, eg_dice, wb, label="Egypt Dice/c (n=60)", color=BLUE)
    ax2.bar(xc + 0.5 * wb, cn_p5,   wb, label="China Prec>.5", color="#FDBA74", edgecolor=ORANGE, linewidth=0.5)
    ax2.bar(xc + 1.5 * wb, eg_p5,   wb, label="Egypt Prec>.5", color="#93C5FD", edgecolor=BLUE, linewidth=0.5)

    ax2.text(5 - 1.5 * wb, 0.828, "0.814", ha="center", fontsize=6.0, fontweight="bold", color="#9A3412")
    ax2.text(5 - 0.5 * wb, 0.606, "0.583", ha="center", fontsize=5.8, fontweight="bold", color=NAVY)
    ax2.text(4 + 1.5 * wb, 0.712, "0.695", ha="center", fontsize=6.0, fontweight="bold", color=NAVY)

    ax2.set_xticks(xc)
    ax2.set_xticklabels(c_labels, fontsize=6.45)
    ax2.set_ylim(0.0, 0.96)
    ax2.set_ylabel("80-Case Nested OOF Score")
    ax2.set_title("(b) 80-Case Center-Stratified Gains (China vs. Egypt)")
    ax2.legend(loc="upper left", ncol=2, fontsize=5.85, frameon=True, facecolor="white", framealpha=0.94)

    fig.tight_layout(w_pad=2.1)
    _save(fig, "fig5_fp_anatomy_and_size")


def make_fig6_loco_ood() -> None:
    """Complete Pure From-Scratch Zero-Shot Egypt (60) -> Unseen China (20) LOCO OOD Transfer."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.0, 3.05), gridspec_kw={"width_ratios": [1.05, 1.32]})

    # Panel (a): Mean6 & Prec>.5 across all 5 pure from-scratch LOCO models (raw vs best ZS Hyst)
    names = ["LOCO B1\n(ResEnc-M\nRaw)", "LOCO M3\n(ResEnc-M\nMW)", "LOCO L-MW\n(ResEnc-L\nMW)", "LOCO ENS\n(L-Raw+MW\narith)", "LOCO L-Raw\n(ResEnc-L\nRaw)"]
    raw_m6 = [0.3763, 0.3743, 0.3191, 0.3519, 0.3698]
    zs_m6  = [0.4232, 0.4404, 0.3585, 0.4549, 0.5004]
    raw_p5 = [0.0302, 0.0114, 0.0105, 0.0186, 0.0123]
    zs_p5  = [0.1341, 0.1746, 0.0556, 0.2273, 0.3158]

    x = np.arange(len(names))
    w = 0.20
    ax1.bar(x - 1.5 * w, raw_m6, w, label="Raw Mean6", color="#CBD5E1")
    ax1.bar(x - 0.5 * w, zs_m6,  w, label="ZS Hyst Mean6", color=NAVY)
    ax1.bar(x + 0.5 * w, raw_p5, w, label="Raw Prec>.5", color="#FDBA74")
    ax1.bar(x + 1.5 * w, zs_p5,  w, label="ZS Hyst Prec>.5", color=ORANGE)

    ax1.text(4 - 0.5 * w, 0.514, "0.500", ha="center", fontsize=6.4, fontweight="bold", color=NAVY)
    ax1.text(4 + 1.5 * w, 0.330, "25.7×!", ha="center", fontsize=6.4, fontweight="bold", color="#9A3412")
    ax1.text(1 + 1.5 * w, 0.189, "15.3×", ha="center", fontsize=6.0, fontweight="bold", color="#9A3412")
    ax1.text(3 + 1.5 * w, 0.241, "12.2×", ha="center", fontsize=6.0, fontweight="bold", color="#9A3412")

    ax1.set_xticks(x)
    ax1.set_xticklabels(names, fontsize=6.3)
    ax1.set_ylim(0, 0.62)
    ax1.set_ylabel("Official China-20 Score (Zero China Labels)")
    ax1.set_title("(a) Representation & Zero-Shot Hyst Transfer")
    ax1.legend(loc="upper left", ncol=2, fontsize=5.9, frameon=True, facecolor="white", framealpha=0.95)

    # Panel (b): Detailed 6-metric comparison highlighting LOCO M5L_raw ZS v3 dominance
    metrics = ["Dice/c", "LesDice", "Prec>.5", "Prec>0", "Rec>.5", "Rec>0", "Mean6"]
    xm = np.arange(len(metrics))
    wb = 0.19
    l_raw_raw = [0.5067, 0.7990, 0.0123, 0.0260, 0.2812, 0.5938, 0.3698]
    l_mw_zs   = [0.3761, 0.8272, 0.0556, 0.2361, 0.1250, 0.5312, 0.3585]
    m3_zs     = [0.4957, 0.7332, 0.1746, 0.3016, 0.3438, 0.5938, 0.4404]
    l_raw_zs3 = [0.5171, 0.7584, 0.3158, 0.4737, 0.3750, 0.5625, 0.5004]

    ax2.bar(xm - 1.5 * wb, l_raw_raw, wb, label="LOCO L-Raw (raw)", color="#93C5FD")
    ax2.bar(xm - 0.5 * wb, l_mw_zs,   wb, label="LOCO L-MW (+ZS v2)", color=SLATE)
    ax2.bar(xm + 0.5 * wb, m3_zs,     wb, label="LOCO M3 (+ZS v2)", color=TEAL)
    ax2.bar(xm + 1.5 * wb, l_raw_zs3, wb, label="LOCO L-Raw (+ZS v3)", color=RED)

    ax2.text(2 + 1.5 * wb, 0.330, "0.316", ha="center", fontsize=6.0, fontweight="bold", color=RED)
    ax2.text(3 + 1.5 * wb, 0.488, "0.474", ha="center", fontsize=6.0, fontweight="bold", color=RED)
    ax2.text(4 + 1.5 * wb, 0.390, "+9.4%", ha="center", fontsize=5.9, fontweight="bold", color=RED)
    ax2.text(6 + 1.5 * wb, 0.515, "0.500", ha="center", fontsize=6.1, fontweight="bold", color=RED)

    ax2.set_xticks(xm)
    ax2.set_xticklabels(metrics, fontsize=6.8)
    ax2.set_ylim(0, 0.94)
    ax2.set_ylabel("Official Score (Unseen China 20)")
    ax2.set_title("(b) 6-Metric OOD Profile: Raw HU vs. Fixed MW")
    ax2.legend(loc="upper right", ncol=2, fontsize=5.85, frameon=True, facecolor="white", framealpha=0.95)

    fig.tight_layout(w_pad=2.2)
    _save(fig, "fig6_loco_ood_reversal")


def main() -> None:
    print(f"Generating final pure from-scratch CVPR 2027 figures in {OUT_DIR} ...")
    make_fig1_pipeline()
    make_fig2_dataset_audit()
    make_fig3_ablation_ladder()
    make_fig4_pr_pareto()
    make_fig5_fp_and_size()
    make_fig6_loco_ood()
    print("All 6 publication figures generated cleanly!")


if __name__ == "__main__":
    main()
