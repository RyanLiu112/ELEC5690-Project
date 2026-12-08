"""Generate publication-ready CVPR 2027 figures (PDF + 300-DPI PNG) from verified artifacts."""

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

# Clean CVPR styling (colorblind-safe Okabe-Ito inspired palette)
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.28,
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
SLATE = "#475569"
LIGHT_BG = "#F8FAFC"


def _save(fig: plt.Figure, stem: str) -> None:
    fig.savefig(OUT_DIR / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.06)
    fig.savefig(OUT_DIR / f"{stem}.png", dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print(f"  [OK] Saved {OUT_DIR / stem}.{{pdf,png}}")


def make_fig1_pipeline() -> None:
    """Clean 2-column teaser schematic of the full metric-aligned TriALS Track A framework."""
    fig, ax = plt.subplots(figsize=(11.2, 3.45))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 32)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc="#EFF6FF", ec=BLUE, title_c=NAVY, lw=1.4):
        p = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.25,rounding_size=0.9",
            facecolor=fc, edgecolor=ec, linewidth=lw,
        )
        ax.add_patch(p)
        # Subtle header bar separator line
        hy = y + h - 2.55
        ax.plot([x + 0.4, x + w - 0.4], [hy, hy], color=ec, lw=0.65, alpha=0.45)
        ax.text(x + w / 2, y + h - 1.28, title, ha="center", va="center",
                fontsize=6.55, fontweight="bold", color=title_c)
        ax.text(x + w / 2, y + (h - 2.55) / 2, body, ha="center", va="center",
                fontsize=5.85, color="#1E293B", linespacing=1.34)

    def arrow(x1, y1, x2, y2, c=SLATE, lw=1.25):
        a = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>,head_length=4.2,head_width=2.4",
                            color=c, linewidth=lw, mutation_scale=1.0)
        ax.add_patch(a)

    # Banner
    ax.text(50, 30.3, "Metric-Aligned Multi-Scale Dual-Representation 3D Framework for TriALS Task 1 (100% Track A — Zero External Data)",
            ha="center", va="center", fontsize=8.4, fontweight="bold", color="#0F172A")

    # Stage 1: Input
    box(0.8, 8.6, 12.6, 14.0, "1. Venous CT",
        "Portal Venous 3D\n512×512×Z (LPS)\n\nEgypt: 623 slices\nChina: 271 slices\n6 empty cases\n[-3024, +13117] HU",
        fc="#F1F5F9", ec=SLATE, title_c="#0F172A")

    # Stage 2: Dual Representation
    box(16.2, 16.8, 16.5, 11.2, "2a. Raw HU Stream",
        "Dataset501 (1-ch)\nCTNormalization\n(z-score clipped)\nHigh OOD calibration\n& strong precision",
        fc="#EFF6FF", ec=BLUE, title_c=NAVY)
    box(16.2, 3.4, 16.5, 11.2, "2b. Multi-Window + OOD",
        "Dataset502 (3-ch, noNorm)\n[-20, 180] Liver narrow\n[-160, 240] Soft tissue\n[-300, 500] Broad portal\n+ CT Physics OOD Aug",
        fc="#F0FDFA", ec=TEAL, title_c="#115E59")

    # Stage 3: Multi-Scale Backbones + Instance-Aware Training
    box(35.8, 16.8, 19.6, 11.2, "3a. Large-FOV ResEnc-L",
        "192³ & 224×160×192 patches\n(3.3–3.4× 3D FOV vs 128³)\n6 stages [1,3,4,6,6,6]\nRaw FP0: 64→26 (−59%)\nEmpty TriALS-29: 0→1.0",
        fc="#EEF2FF", ec=NAVY, title_c=NAVY)
    box(35.8, 3.4, 19.6, 11.2, "3b. Instance-Aware Loss",
        "Dust-filtered (<10 mm³)\nInv-√Vol Patch Sampler\n+ ROI-Scoped Blob Loss\n(1−w)·Global + w·LocalShell\n<100mm³ Rec>0: 0→100%",
        fc="#FFF7ED", ec=ORANGE, title_c="#9A3412")

    ax.plot([45.6, 45.6], [14.9, 16.5], linestyle=":", color=ORANGE, lw=1.4)

    # Stage 4: Consensus Fusion
    box(58.4, 8.6, 13.8, 14.0, "4. Consensus Fusion",
        "Cross-Backbone &\nCross-Representation\n3D Softmax Maps\n\n• Arithmetic mean\n• Hybrid Arith + Geom\n  (suppresses single-\n  model 0.99 FPs)",
        fc="#FAF5FF", ec=PURPLE, title_c="#5B21B6")

    # Stage 5: Metric-Aligned 3D Hysteresis
    box(75.0, 8.6, 13.8, 14.0, "5. 3D Hysteresis",
        "Leak-Free Nested CV\n(Exact Memoized Grid)\n\n• τ_seed / τ_grow split\n• 1-vox 3D closing\n• Disable 0.85 bypass\n• Multi-slice rescue &\n  dominant-mass floor",
        fc="#FEF2F2", ec=RED, title_c="#991B1B")

    # Stage 6: Output
    box(91.4, 8.6, 7.8, 14.0, "6. Output",
        "Binary\n{0, 1}\nuint8\n\nOfficial\n6-Metric\nevaluate.py\n(unmod.)",
        fc="#ECFDF5", ec="#059669", title_c="#065F46")

    # Arrows
    arrow(13.7, 17.8, 15.9, 22.0, BLUE)
    arrow(13.7, 13.4, 15.9, 9.0, TEAL)
    arrow(33.0, 22.4, 35.5, 22.4, NAVY)
    arrow(33.0, 9.0, 35.5, 9.0, ORANGE)
    arrow(33.0, 20.3, 35.5, 11.2, SLATE, lw=0.85)
    arrow(33.0, 11.2, 35.5, 20.3, SLATE, lw=0.85)
    arrow(55.7, 22.0, 58.1, 17.8, PURPLE)
    arrow(55.7, 9.2, 58.1, 13.4, PURPLE)
    arrow(72.5, 15.6, 74.7, 15.6, RED)
    arrow(89.1, 15.6, 91.1, 15.6, "#059669")

    # Bottom gain callout strip
    strip = FancyBboxPatch((0.8, 0.45), 98.4, 2.0, boxstyle="round,pad=0.08,rounding_size=0.45",
                           facecolor="#0F172A", edgecolor="none")
    ax.add_patch(strip)
    ax.text(50, 1.45,
            "Fold-0 vs Vanilla B0 (250ep):  Dice/case 0.3965→0.5778 (+18.1%)  |  Prec>.5 0.1529→0.6818 (4.46×)  |  Mean6 0.4496→0.6406 (+19.1%)  |  LOCO OOD Prec>.5: 15.3×",
            ha="center", va="center", fontsize=5.95, color="white", fontweight="bold")

    _save(fig, "fig1_pipeline")


def make_fig2_dataset_audit() -> None:
    """Plot real 80-case TriALS lesion volume shift & axial Z-depth FOV shift."""
    inst_rows = list(csv.DictReader(open(ARTIFACTS / "lesion_instances.csv")))
    man_rows = list(csv.DictReader(open(ARTIFACTS / "dataset_manifest.csv")))

    eg_v = np.array([float(r["volume_mm3"]) for r in inst_rows if r["center"] == "egypt"])
    cn_v = np.array([float(r["volume_mm3"]) for r in inst_rows if r["center"] == "china"])

    eg_z = np.array([int(r["shape_z"]) for r in man_rows if r["center"] == "egypt"])
    cn_z = np.array([int(r["shape_z"]) for r in man_rows if r["center"] == "china"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.4, 2.85))

    bins = np.linspace(-0.6, 6.7, 26)
    ax1.hist(np.log10(eg_v), bins=bins, alpha=0.65, color=BLUE, label=f"Egypt (n={len(eg_v)}, med=1.22k mm³)")
    ax1.hist(np.log10(cn_v), bins=bins, alpha=0.72, color=ORANGE, label=f"China (n={len(cn_v)}, med=27.4k mm³)")
    ax1.axvline(np.log10(10.0), color=RED, linestyle="--", lw=1.2, label="Dust filter (10 mm³; 7 China frags)")
    ax1.axvline(np.log10(1532.17), color="#0F172A", linestyle=":", lw=1.1, label="Global median (1,532 mm³)")
    ax1.set_xticks([0, 1, 2, 3, 4, 5, 6])
    ax1.set_xticklabels(["1", "10", "10²", "10³", "10⁴", "10⁵", "10⁶"])
    ax1.set_ylim(0, 34)
    ax1.set_xlabel("6-Connected Lesion Volume (mm³, log scale)")
    ax1.set_ylabel("Lesion Instance Count")
    ax1.set_title("(a) Lesion Volume Shift (22× Median Gap)")
    ax1.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, fontsize=6.3)

    zbins = np.linspace(150, 850, 20)
    ax2.hist(eg_z, bins=zbins, alpha=0.65, color=BLUE, label=f"Egypt (n=60, med={int(np.median(eg_z))} slices; 6 empty)")
    ax2.hist(cn_z, bins=zbins, alpha=0.72, color=ORANGE, label=f"China (n=20, med={int(np.median(cn_z))} slices; 0 empty)")
    ax2.axvline(np.median(eg_z), color=NAVY, linestyle="--", lw=1.2)
    ax2.axvline(np.median(cn_z), color="#9A3412", linestyle="--", lw=1.2)
    ax2.annotate("2.3× Z-FOV\nshift", xy=(447, 11.2), ha="center", fontsize=7.4, fontweight="bold", color="#0F172A")
    ax2.annotate("", xy=(271, 10.3), xytext=(623, 10.3),
                 arrowprops=dict(arrowstyle="<->", color="#0F172A", lw=1.1))
    ax2.set_ylim(0, 21)
    ax2.set_xlabel("Axial Scan Depth (Number of Z Slices)")
    ax2.set_ylabel("Patient Scan Count")
    ax2.set_title("(b) Cross-Center Axial FOV Disparity")
    ax2.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, fontsize=6.3)

    fig.tight_layout(w_pad=2.4)
    _save(fig, "fig2_dataset_audit")


def make_fig3_ablation_ladder() -> None:
    """Grouped progression chart across our controlled Fold-0 250ep iteration ladder."""
    labels = [
        "B0\n(PlainConv)",
        "B1\n(ResEnc-M)",
        "M1\n(+MW/OOD)",
        "M2a\n(+InstUni)",
        "M2b\n(+InstVol)",
        "M3\n(+Blob 0.5)",
        "M3\n+Hyst v1",
        "M3\n+Hyst v2",
        "B2\n(ResEnc-L)",
        "M5L_raw\n+Hyst v2",
        "ENS(B1,M3)\n+Hyst v2",
        "ENS(4-mod)\n+Hyst v2",
    ]
    # Exact verified values from unmodified vendor/trials_eval/evaluate.py (artifacts/experiment_log.csv)
    dice_c = [0.3965, 0.4618, 0.4255, 0.4880, 0.4784, 0.5260, 0.5287, 0.5352, 0.5032, 0.5510, 0.5604, 0.5754]
    prec50 = [0.1529, 0.1705, 0.1892, 0.1892, 0.2143, 0.1935, 0.2754, 0.4250, 0.2857, 0.4103, 0.4571, 0.6818]
    rec50  = [0.4333, 0.5000, 0.4667, 0.4667, 0.5000, 0.6000, 0.6333, 0.5667, 0.4667, 0.5333, 0.5333, 0.5000]
    mean6  = [0.4496, 0.4775, 0.4952, 0.4898, 0.5000, 0.5359, 0.5625, 0.5737, 0.5176, 0.5708, 0.5891, 0.6406]

    x = np.arange(len(labels))
    w = 0.20

    fig, ax = plt.subplots(figsize=(9.6, 3.1))
    b1 = ax.bar(x - 1.5 * w, dice_c, w, label="Dice / case", color=BLUE)
    b2 = ax.bar(x - 0.5 * w, prec50, w, label="Precision (IoU>0.5)", color=TEAL)
    b3 = ax.bar(x + 0.5 * w, rec50,  w, label="Recall (IoU>0.5)", color=ORANGE)
    ax.plot(x + 1.2 * w, mean6, "o-", color="#0F172A", lw=1.8, markersize=4.8, label="Mean of 6 Official Metrics", zorder=5)

    for xi, mv in zip(x, mean6):
        ax.text(xi + 1.2 * w, mv + 0.018, f"{mv:.3f}", ha="center", va="bottom",
                fontsize=6.2, fontweight="bold", color="#0F172A")

    # Stage dividers
    ax.axvline(5.5, color=SLATE, linestyle=":", lw=1.0)
    ax.axvline(7.5, color=SLATE, linestyle=":", lw=1.0)
    ax.axvline(9.5, color=SLATE, linestyle=":", lw=1.0)
    ax.text(2.5, 0.725, "Wave 1–2: ResEnc-M Raw Argmax", ha="center", fontsize=6.9, color=SLATE, fontweight="bold")
    ax.text(6.5, 0.725, "Hysteresis", ha="center", fontsize=6.9, color=SLATE, fontweight="bold")
    ax.text(8.5, 0.725, "Wave 3: ResEnc-L", ha="center", fontsize=6.9, color=SLATE, fontweight="bold")
    ax.text(10.5, 0.725, "Ensembles", ha="center", fontsize=6.9, color=SLATE, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=6.7)
    ax.set_ylim(0.0, 0.78)
    ax.set_ylabel("Official Score (0–1, Higher is Better)")
    ax.set_title("Fold-0 Equal-Budget (250 ep) Iterative Progression — Official evaluate.py (Mean6: 0.4496 → 0.6406, +19.1%)", pad=22)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.005), ncol=4, frameon=True, facecolor="white", framealpha=0.95)
    fig.tight_layout()
    _save(fig, "fig3_ablation_ladder")


def make_fig4_pr_pareto() -> None:
    """Precision-Recall scatter across all 48 verified Fold-0 runs from experiment_log.csv."""
    rows = [r for r in csv.DictReader(open(ARTIFACTS / "experiment_log.csv")) if r["scope"] == "fold0_ablation"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.8, 3.25))

    for r in rows:
        eid = r["exp_id"]
        p5, r5 = float(r["lesion_precision"]), float(r["lesion_recall"])
        p0, r0 = float(r["lesion_precision_greater_zero"]), float(r["lesion_recall_greater_zero"])
        is_ens = eid.startswith("ENS_")
        is_l = ("ResEncL" in eid) or ("B2L" in eid) or ("M5L" in eid)
        if "calibrated_v2" in eid or "hysteresis_v2" in eid:
            mk, sz = "s", 44
        elif "hysteresis_innercv" in eid:
            mk, sz = "^", 44
        else:
            mk, sz = "o", 36

        if is_ens and is_l:
            c = RED
        elif is_ens:
            c = PURPLE
        elif is_l:
            c = TEAL
        else:
            c = BLUE
        ax1.scatter(r5, p5, c=c, marker=mk, s=sz, alpha=0.86, edgecolors="white", linewidths=0.4)
        ax2.scatter(r0, p0, c=c, marker=mk, s=sz, alpha=0.86, edgecolors="white", linewidths=0.4)

    # Annotate key landmarks
    ann50 = [
        ("B0 raw", 0.4333, 0.1529, (-2, -13)),
        ("M3 raw", 0.6000, 0.1935, (-16, -12)),
        ("M3+v1", 0.6333, 0.2754, (-28, 6)),
        ("M3+v2", 0.5667, 0.4250, (5, 3)),
        ("B2L raw", 0.4667, 0.2857, (-28, 7)),
        ("M5L_raw+v2", 0.5333, 0.4103, (4, -9)),
        ("ENS(B1,M3)+v2", 0.5333, 0.4571, (5, 3)),
        ("ENS(4-mod)+v2\n(P=0.682!)", 0.5000, 0.6818, (6, -10)),
    ]
    for txt, rx, py, off in ann50:
        ax1.annotate(txt, (rx, py), xytext=off, textcoords="offset points", fontsize=6.0, fontweight="bold", color="#0F172A")

    ann0 = [
        ("B0 raw", 0.6667, 0.2353, (-12, -12)),
        ("M3 raw (0.833)", 0.8333, 0.2688, (-46, -12)),
        ("M3_add (0.867)", 0.8667, 0.2430, (-52, 6)),
        ("M5L_raw", 0.8000, 0.3750, (-34, 7)),
        ("ENS(B1,M3)+v2", 0.6333, 0.5429, (5, 2)),
        ("ENS(4-mod)+v2\n(P0=0.727!)", 0.5333, 0.7273, (6, -8)),
    ]
    for txt, rx, py, off in ann0:
        ax2.annotate(txt, (rx, py), xytext=off, textcoords="offset points", fontsize=6.0, fontweight="bold", color="#0F172A")

    # Custom legend
    handles = [
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=BLUE, label="ResEnc-M / PlainConv", markersize=6.5),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=TEAL, label="ResEnc-L (single)", markersize=6.5),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=PURPLE, label="ResEnc-M Ensemble", markersize=6.5),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=RED, label="Cross-Backbone Ens.", markersize=6.5),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=SLATE, label="Raw argmax", markersize=5.8),
        plt.Line2D([0], [0], marker="^", color="w", markerfacecolor=SLATE, label="Hyst v1 (rescue=0.85)", markersize=6.2),
        plt.Line2D([0], [0], marker="s", color="w", markerfacecolor=SLATE, label="Hyst v2 (rescue off)", markersize=5.8),
    ]

    ax1.set_xlabel("Lesion Recall (IoU > 0.5)")
    ax1.set_ylabel("Lesion Precision (IoU > 0.5)")
    ax1.set_title("(a) Strict Detection Frontier (IoU > 0.5, 48 Runs)")
    ax1.set_xlim(0.38, 0.675)
    ax1.set_ylim(0.10, 0.74)

    ax2.set_xlabel("Lesion Recall (IoU > 0)")
    ax2.set_ylabel("Lesion Precision (IoU > 0)")
    ax2.set_title("(b) Any-Overlap Detection Frontier (IoU > 0, 48 Runs)")
    ax2.set_xlim(0.49, 0.90)
    ax2.set_ylim(0.18, 0.79)

    fig.legend(handles=handles, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.07), frameon=True, facecolor="white")
    fig.tight_layout(rect=[0, 0.05, 1, 1], w_pad=2.5)
    _save(fig, "fig4_pr_pareto")


def make_fig5_fp_and_size() -> None:
    """Two-panel error analysis: (a) Raw FP distance anatomy; (b) Size-stratified recall (IoU>0)."""
    models = ["B0", "B1", "M1", "M2b", "M3", "M3_add", "M5L_add", "M5L_raw", "B2_ResEncL"]
    sat   = np.array([1,  0,  1,  2,  1,  6,  3,  1,  2])
    peri  = np.array([11, 16, 10, 12, 13, 16, 11, 10, 7])
    near  = np.array([30, 26, 17, 23, 34, 33, 16, 16, 8])
    dist  = np.array([16, 16, 13, 10, 14, 14, 18, 5,  9])
    empty = np.array([4,  6,  5,  2,  3,  9,  2,  2,  0])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.4, 3.05), gridspec_kw={"width_ratios": [1.28, 1.0]})
    x = np.arange(len(models))
    ax1.bar(x, sat, label="Satellite (<5 mm)", color="#0EA5E9")
    ax1.bar(x, peri, bottom=sat, label="Perilesional (5–30 mm)", color=TEAL)
    ax1.bar(x, near, bottom=sat + peri, label="Nearby (30–100 mm)", color=AMBER)
    ax1.bar(x, dist, bottom=sat + peri + near, label="Distant (≥100 mm, extra-hep.)", color=RED)
    ax1.bar(x, empty, bottom=sat + peri + near + dist, label="Empty case (TriALS-29)", color="#0F172A")

    totals = sat + peri + near + dist + empty
    for xi, tot, emp in zip(x, totals, empty):
        tag = f"{tot}\n(0 emp!)" if emp == 0 else f"{tot}"
        ax1.text(xi, tot + 1.5, tag, ha="center", va="bottom", fontsize=6.2,
                 fontweight="bold", color=("#059669" if emp == 0 else "#0F172A"))

    ax1.set_xticks(x)
    ax1.set_xticklabels(models, rotation=22, ha="right", fontsize=7.0)
    ax1.set_ylabel("Pure False-Positive Components (IoU = 0)")
    ax1.set_ylim(0, 108)
    ax1.set_title("(a) Fold-0 Raw FP Anatomy (prob ≥ 0.50)")
    ax1.legend(loc="upper right", ncol=1, fontsize=6.0, frameon=True, facecolor="white", framealpha=0.94)

    # Panel (b): Size-stratified recall (IoU > 0) across Fold 0 (30 GT lesions)
    bins = ["<100 mm³\n(n=5)", "100–1k\n(n=8)", "1k–10k\n(n=10)", "≥10k mm³\n(n=7)"]
    xb = np.arange(len(bins))
    wb = 0.19
    r_b0  = [0.00, 0.750, 0.700, 1.000]
    r_b1  = [0.20, 0.750, 0.700, 1.000]
    r_m2b = [0.20, 0.875, 0.600, 1.000]
    r_m3  = [1.00, 0.875, 0.700, 0.857]

    ax2.bar(xb - 1.5 * wb, r_b0,  wb, label="B0 (PlainConv)", color=SLATE)
    ax2.bar(xb - 0.5 * wb, r_b1,  wb, label="B1 (ResEnc-M)", color=BLUE)
    ax2.bar(xb + 0.5 * wb, r_m2b, wb, label="M2b (+InstVol)", color=TEAL)
    ax2.bar(xb + 1.5 * wb, r_m3,  wb, label="M3 (+Blob 0.5)", color=ORANGE)
    ax2.text(0 + 1.5 * wb, 1.02, "5/5!", ha="center", va="bottom", fontsize=6.8, fontweight="bold", color=ORANGE)

    ax2.set_xticks(xb)
    ax2.set_xticklabels(bins, fontsize=7.2)
    ax2.set_ylim(0, 1.15)
    ax2.set_ylabel("Lesion Detection Recall (IoU > 0)")
    ax2.set_title("(b) Size-Stratified Recall (Raw Argmax)")
    ax2.legend(loc="lower right", fontsize=6.2, frameon=True, facecolor="white", framealpha=0.92)

    fig.tight_layout()
    _save(fig, "fig5_fp_anatomy_and_size")


def make_fig6_loco_ood() -> None:
    """Zero-shot Egypt (60) -> Unseen China (20) LOCO OOD transfer reversal chart."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.5, 2.85), gridspec_kw={"width_ratios": [1.0, 1.38]})

    names = ["LOCO B1\nraw", "LOCO B1\n+ZS Hyst v2", "LOCO M3\nraw", "LOCO M3\n+ZS Hyst v2"]
    ccs = [364, 82, 961, 63]
    cols = [BLUE, NAVY, "#FB923C", ORANGE]
    bars = ax1.bar(np.arange(4), ccs, color=cols, width=0.58)
    for b, v in zip(bars, ccs):
        ax1.text(b.get_x() + b.get_width() / 2, v + 22, f"{v}", ha="center", fontsize=7.5, fontweight="bold")
    ax1.annotate("−77.5% CCs\n(0 Rec>.5 lost)", xy=(1, 145), xytext=(0.48, 560),
                 arrowprops=dict(arrowstyle="->", color=NAVY, lw=1.0), ha="center", fontsize=6.4, color=NAVY, fontweight="bold")
    ax1.annotate("−93.4% CCs!\n(0 Rec>.5 lost)", xy=(3, 125), xytext=(2.85, 590),
                 arrowprops=dict(arrowstyle="->", color="#9A3412", lw=1.1), ha="center", fontsize=6.6, color="#9A3412", fontweight="bold")
    ax1.set_xticks(np.arange(4))
    ax1.set_xticklabels(names, fontsize=6.9)
    ax1.set_ylim(0, 1100)
    ax1.set_ylabel("Total Predicted 6-Conn Components")
    ax1.set_title("(a) OOD Component Collapse")

    metrics = ["Dice/case", "Prec>.5", "Prec>0", "Rec>.5", "Rec>0", "Mean6"]
    xm = np.arange(len(metrics))
    w = 0.20
    b1_raw = [0.4994, 0.0302, 0.0495, 0.3438, 0.5625, 0.3763]
    b1_zs  = [0.5050, 0.1341, 0.2195, 0.3438, 0.5625, 0.4232]
    m3_raw = [0.4771, 0.0114, 0.0219, 0.3438, 0.6562, 0.3743]
    m3_zs  = [0.4957, 0.1746, 0.3016, 0.3438, 0.5938, 0.4404]

    ax2.bar(xm - 1.5 * w, b1_raw, w, label="LOCO B1 raw", color="#93C5FD")
    ax2.bar(xm - 0.5 * w, b1_zs,  w, label="LOCO B1 + ZS Hyst v2", color=NAVY)
    ax2.bar(xm + 0.5 * w, m3_raw, w, label="LOCO M3 raw", color="#FDBA74")
    ax2.bar(xm + 1.5 * w, m3_zs,  w, label="LOCO M3 + ZS Hyst v2", color=ORANGE)

    ax2.text(1 + 1.5 * w, 0.19, "15.3×!", ha="center", fontsize=6.2, fontweight="bold", color="#9A3412")
    ax2.text(2 + 1.5 * w, 0.315, "13.8×!", ha="center", fontsize=6.2, fontweight="bold", color="#9A3412")
    ax2.text(5 + 1.5 * w, 0.455, "0.440", ha="center", fontsize=6.0, fontweight="bold", color="#9A3412")

    ax2.set_xticks(xm)
    ax2.set_xticklabels(metrics, fontsize=7.0)
    ax2.set_ylim(0, 0.82)
    ax2.set_ylabel("Official Score (Zero China Labels Used)")
    ax2.set_title("(b) Zero-Shot Egypt → China Official Metrics")
    ax2.legend(loc="upper left", ncol=2, fontsize=6.0, frameon=True, facecolor="white", framealpha=0.94)

    fig.tight_layout(w_pad=2.4)
    _save(fig, "fig6_loco_ood_reversal")


def main() -> None:
    print(f"Generating CVPR 2027 figures in {OUT_DIR} ...")
    make_fig1_pipeline()
    make_fig2_dataset_audit()
    make_fig3_ablation_ladder()
    make_fig4_pr_pareto()
    make_fig5_fp_and_size()
    make_fig6_loco_ood()
    print("All 6 figures generated cleanly!")


if __name__ == "__main__":
    main()
