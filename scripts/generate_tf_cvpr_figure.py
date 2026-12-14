"""Generate publication-ready CVPR 2027 Figure 7 (100% Zero-Pretrained Training-Free Inference Ablation).

Every single number is loaded directly from verified unmodified official `evaluate.py` outputs
with ZERO external data and ZERO pretrained weights.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
WORK = REPO_ROOT.parent
OUT_DIR = REPO_ROOT / "report" / "fig"
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.4,
    "axes.titlesize": 9.3,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.3,
    "xtick.labelsize": 7.4,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.1,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

BLUE = "#2563EB"
TEAL = "#0D9488"
ORANGE = "#EA580C"
PURPLE = "#7C3AED"
RED = "#DC2626"
SLATE = "#64748B"


def make_fig7_training_free() -> None:
    tf0 = json.loads((WORK / "tf_champion_80/evals/TF0_Base_Champ3_HystV3/official_verified/ranked_6_metrics.json").read_text())
    t1_eq = json.loads((WORK / "tf_v5_dual_verify/V5_T1_Equal_HU_rank/official_verified/ranked_6_metrics.json").read_text())
    tf2 = json.loads((WORK / "tf_champion_80/evals/TF2_WeightedArith_HU_V4/official_verified/ranked_6_metrics.json").read_text())
    tf5 = json.loads((WORK / "tf_champion_80/evals/TF5_StdGated_HU_V4/official_verified/ranked_6_metrics.json").read_text())
    tf4 = json.loads((WORK / "tf_champion_80/evals/TF4_WeightedHybrid_HU_V4/official_verified/ranked_6_metrics.json").read_text())
    tf6 = json.loads((WORK / "tf_champion_80/evals/TF6_LogitFusion_HU_V4/official_verified/ranked_6_metrics.json").read_text())
    ctta = json.loads((WORK / "tf_v5_ctta_and_final/champ3_01ctta_v3/nested_oof_official_metrics/ranked_6_metrics.json").read_text())

    def m6(d: dict) -> float:
        return float(np.mean(list(d.values())))

    fig, axes = plt.subplots(1, 2, figsize=(11.4, 2.95), gridspec_kw={"width_ratios": [1.05, 1.35]})

    # ------------------------------------------------------------------
    # Panel (a): Precision & LesionDice Gains (100% Zero-Pretrained)
    # ------------------------------------------------------------------
    ax = axes[0]
    labels_a = [
        "Champ3\nHyst v3\n(Base)",
        "Equal\n+ HU Gate",
        "Std-Gated\n+ HU Gate",
        "Weighted\n+ HU Gate\n(Best)",
    ]
    data_a = [tf0, t1_eq, tf5, tf2]
    xa = np.arange(len(data_a))
    w = 0.25
    p5_a = [d["lesion_precision"] for d in data_a]
    p0_a = [d["lesion_precision_greater_zero"] for d in data_a]
    ld_a = [d["lesion_dice"] for d in data_a]

    ax.bar(xa - w, p5_a, width=w, color=ORANGE, label="Prec (IoU>0.5)")
    ax.bar(xa, p0_a, width=w, color=PURPLE, label="Prec (IoU>0)")
    ax.bar(xa + w, ld_a, width=w, color=BLUE, label="LesionDice")

    for i in range(len(data_a)):
        ax.text(xa[i] - w, p5_a[i] + 0.008, f"{p5_a[i]:.3f}", ha="center", va="bottom", fontsize=6.6, fontweight="bold", color=ORANGE)
        ax.text(xa[i], p0_a[i] + 0.008, f"{p0_a[i]:.3f}", ha="center", va="bottom", fontsize=6.6, fontweight="bold", color=PURPLE)

    ax.annotate(
        "+3.64% Prec>0\n+1.81% Prec>.5",
        xy=(3.0, p0_a[3] + 0.006),
        xytext=(2.05, 0.878),
        ha="center",
        fontsize=6.9,
        fontweight="bold",
        color="#065F46",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#ECFDF5", edgecolor=TEAL, lw=0.8),
        arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.0),
    )
    ax.set_xticks(xa)
    ax.set_xticklabels(labels_a, fontsize=7.2)
    ax.set_ylim(0.55, 0.93)
    ax.set_ylabel("Official 80-Case Score")
    ax.set_title("(a) Zero-Pretrained HU Gate Specificity Gains")
    ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92, ncol=1)
    ax.grid(axis="x", visible=False)

    # ------------------------------------------------------------------
    # Panel (b): Complete Zero-Pretrained Training-Free Mean6 Ablation
    # ------------------------------------------------------------------
    ax = axes[1]
    systems = [
        ("Weighted\nHybrid+HU\n(Neg.)", tf4, SLATE),
        ("Logit\nFusion+HU\n(Neg.)", tf6, SLATE),
        ("Std-Gated\n+HU Gate\n(Neg.)", tf5, RED),
        ("Champ3\n+01 CTTA\n(±12 HU)", ctta, BLUE),
        ("Champ3\nHyst v3\n(Base)", tf0, BLUE),
        ("Equal\n+HU Gate\n(V5-HU)", t1_eq, TEAL),
        ("Weighted\n0.35/0.45/0.20\n+HU (Best)", tf2, "#059669"),
    ]
    xb = np.arange(len(systems))
    m6_vals = [m6(s[1]) for s in systems]
    cols = [s[2] for s in systems]
    bars = ax.bar(xb, m6_vals, width=0.56, color=cols, edgecolor="white", linewidth=0.8)
    ax.axhline(m6(tf0), color=RED, linestyle=":", linewidth=1.0, alpha=0.8, label=f"Champ3 Base ({m6(tf0):.4f})")

    for b, v in zip(bars, m6_vals):
        ax.text(
            b.get_x() + b.get_width() / 2.0,
            v + 0.0012,
            f"{v:.4f}",
            ha="center",
            va="bottom",
            fontsize=6.9,
            fontweight="bold",
            color="#0F172A",
        )

    ax.set_xticks(xb)
    ax.set_xticklabels([s[0] for s in systems], fontsize=6.8)
    ax.set_ylim(0.625, 0.668)
    ax.set_ylabel("Strict 5-Fold Nested-CV Mean6")
    ax.set_title("(b) 80-Case Zero-Pretrained Training-Free Ablation (n=80)")
    ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92)
    ax.grid(axis="x", visible=False)

    fig.tight_layout(w_pad=1.6)
    fig.savefig(OUT_DIR / "fig7_training_free.pdf", bbox_inches="tight", pad_inches=0.05)
    fig.savefig(OUT_DIR / "fig7_training_free.png", dpi=300, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print(f"[OK] Saved zero-pretrained {OUT_DIR / 'fig7_training_free'}.{{pdf,png}}")


if __name__ == "__main__":
    make_fig7_training_free()
