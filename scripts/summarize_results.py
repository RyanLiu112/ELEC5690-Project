"""Aggregate all completed TriALS official 6-metric evaluations into a clean ranked table."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

from trials_g02.eval.official_eval import RANKED_METRICS, compute_course_ranks, parse_official_metrics_csv


def _collect_group(base_dir: Path) -> Dict[str, Dict[str, float]]:
    out: Dict[str, Dict[str, float]] = {}
    if not base_dir.exists():
        return out
    for mcsv in sorted(base_dir.rglob("metrics.csv")):
        rel = mcsv.relative_to(base_dir)
        label = "/".join(rel.parts[:-1]) or base_dir.name
        try:
            out[label] = parse_official_metrics_csv(mcsv)
        except Exception as exc:
            print(f"[warn] Could not parse {mcsv}: {exc}")
    return out


def _format_table(title: str, methods: Dict[str, Dict[str, float]]) -> str:
    if not methods:
        return f"## {title}\n\n_No completed evaluations yet._\n"
    ranked = compute_course_ranks(methods)
    cols = [
        ("lesion_dice_per_case", "Dice/case"),
        ("lesion_dice", "LesionDice"),
        ("lesion_precision", "Prec>.5"),
        ("lesion_precision_greater_zero", "Prec>0"),
        ("lesion_recall", "Rec>.5"),
        ("lesion_recall_greater_zero", "Rec>0"),
    ]
    lines: List[str] = [
        f"## {title}",
        "",
        "| Run | " + " | ".join(h for _, h in cols) + " | Mean6 | MeanRank |",
        "| :--- | " + " | ".join("---:" for _ in cols) + " | ---: | ---: |",
    ]
    for name, vals in ranked.items():
        mean6 = sum(vals[k] for k, _ in cols) / len(cols)
        row = " | ".join(f"{vals[k]:.4f}" for k, _ in cols)
        lines.append(f"| `{name}` | {row} | {mean6:.4f} | {vals['mean_rank']:.3f} |")
    lines.append("")
    return "\n".join(lines)


def _format_diagnostics(base_dir: Path) -> str:
    if not base_dir.exists():
        return ""
    lines: List[str] = []
    for djson in sorted(base_dir.rglob("diagnostics_summary.json")):
        rel = djson.relative_to(base_dir)
        label = "/".join(rel.parts[:-1])
        data: Dict[str, Any] = json.loads(djson.read_text(encoding="utf-8"))
        sr = data.get("size_stratified_recall", {})
        bc = data.get("by_center", {})
        lines.append(f"- **`{label}`**:")
        if bc:
            parts = [f"{c}: dice={v['mean_case_dice']:.4f} (P.5={v['prec_gt05']:.3f}, R.5={v['rec_gt05']:.3f})" for c, v in bc.items()]
            lines.append("  - Centers: " + "; ".join(parts))
        if sr:
            parts = [f"{b}(n={v['n_lesions']}): R0={v['recall_iou_gt0']:.3f}/R.5={v['recall_iou_gt05']:.3f}" for b, v in sr.items()]
            lines.append("  - Size bins: " + "; ".join(parts))
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize all TriALS evaluation runs.")
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    sections = [
        "# TriALS Overnight Evaluation Summary",
        "",
        _format_table("Fold 0 Equal-Budget Ablations (250ep)", _collect_group(args.work_dir / "eval_ablation")),
        _format_table("Individual 5-Fold CV Val Folds", _collect_group(args.work_dir / "eval_folds")),
        _format_table("Full 80-Case OOF (Raw & Nested-CV Calibrated)", _collect_group(args.work_dir / "eval")),
        _format_table("Cross-Center LOCO OOD (Egypt 60 -> China 20)", _collect_group(args.work_dir / "eval_loco")),
    ]

    diag_blocks = []
    for sub in ("eval_ablation", "eval", "eval_loco"):
        txt = _format_diagnostics(args.work_dir / sub)
        if txt:
            diag_blocks.append(f"### Diagnostics (`{sub}`)\n\n{txt}\n")
    if diag_blocks:
        sections.append("## Stratified Diagnostics\n\n" + "\n".join(diag_blocks))

    cal_lines: List[str] = []
    for cjson in sorted(args.work_dir.rglob("calibration_summary.json")):
        rel = cjson.relative_to(args.work_dir)
        label = "/".join(rel.parts[:-1])
        try:
            cd = json.loads(cjson.read_text(encoding="utf-8"))
            dc = cd.get("deployment_config", {})
            nm = cd.get("nested_cv_oof_metrics", {})
            am = cd.get("argmax_fast_metrics") or {}
            cal_lines.append(
                f"- **`{label}`**: best_cfg=`seed={dc.get('tau_seed')}, grow={dc.get('tau_grow')}, "
                f"min_vol={dc.get('min_volume_mm3')}, min_z={dc.get('min_z_span')}, "
                f"rescue={dc.get('high_conf_rescue')}, rmv={dc.get('rescue_min_vol_mm3', 0)}, "
                f"close={dc.get('close_iters', 0)}, rel={dc.get('min_rel_vol_ratio', 0)}` | "
                f"nested_oof: Dice/c={nm.get('lesion_dice_per_case', 0):.4f}, "
                f"LDice={nm.get('lesion_dice', 0):.4f}, P.5={nm.get('lesion_precision', 0):.4f}, "
                f"P0={nm.get('lesion_precision_greater_zero', 0):.4f}, R.5={nm.get('lesion_recall', 0):.4f}, "
                f"R0={nm.get('lesion_recall_greater_zero', 0):.4f}"
                + (f" (raw Dice/c={am.get('lesion_dice_per_case', 0):.4f})" if am else "")
            )
        except Exception as exc:
            cal_lines.append(f"- `{label}`: parse error: {exc}")
    if cal_lines:
        sections.append("## 3D Hysteresis Calibration Summaries\n\n" + "\n".join(cal_lines) + "\n")

    # Empty venous-phase case check (official per_case_metrics.csv)
    empty_ids = {"TriALS-29", "TriALS-63", "TriALS-68", "TriALS-76", "TriALS-79", "TriALS-95"}
    emp_lines: List[str] = []
    for pcsv in sorted(args.work_dir.rglob("per_case_metrics.csv")):
        rel = pcsv.relative_to(args.work_dir)
        label = "/".join(rel.parts[:-1])
        hits = []
        import csv as _csv
        with open(pcsv, "r", encoding="utf-8") as f:
            for row in _csv.DictReader(f):
                cid = row.get("Image_gt", "").strip()
                if cid in empty_ids:
                    hits.append(f"{cid}={float(row['DSC']):.1f}")
        if hits:
            emp_lines.append(f"- `{label}`: " + ", ".join(hits))
    if emp_lines:
        sections.append("## Empty Venous-Phase Case Specificity (1.0 = zero FP)\n\n" + "\n".join(emp_lines) + "\n")

    fp_lines: List[str] = []
    for fjson in sorted(args.work_dir.rglob("*fp_analysis.json")):
        rel = fjson.relative_to(args.work_dir)
        label = str(rel).replace("/fp_analysis.json", "").replace("_fp_analysis.json", "")
        try:
            fd = json.loads(fjson.read_text(encoding="utf-8"))
            ov = fd.get("overall", {})
            fp_lines.append(
                f"- **`{label}`**: TP.5={ov.get('n_TP_gt05')} | bdr(0-.5)={ov.get('n_borderline_0_05')} | "
                f"FP0={ov.get('n_FP_zero_overlap')} (med_vol={ov.get('fp_median_vol_mm3')}mm³, "
                f"med_peak={ov.get('fp_median_peak_prob')}) | "
                f"vol={ov.get('fp_vol_buckets')} | z={ov.get('fp_z_span')} | "
                f"peak={ov.get('fp_peak_prob')} | dist={ov.get('fp_dist_to_gt')}"
            )
            for cname, cov in fd.get("by_center", {}).items():
                fp_lines.append(
                    f"  - `{cname}`: TP.5={cov.get('n_TP_gt05')}, bdr={cov.get('n_borderline_0_05')}, "
                    f"FP0={cov.get('n_FP_zero_overlap')} | vol={cov.get('fp_vol_buckets')} | dist={cov.get('fp_dist_to_gt')}"
                )
        except Exception as exc:
            fp_lines.append(f"- `{label}`: parse error: {exc}")
    if fp_lines:
        sections.append("## False-Positive Component Anatomy (Raw prob >= 0.50)\n\n" + "\n".join(fp_lines) + "\n")

    report = "\n".join(sections)
    print(report)
    out_path = args.out or (args.work_dir / "RESULTS_SUMMARY.md")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(report, encoding="utf-8")


if __name__ == "__main__":
    main()
