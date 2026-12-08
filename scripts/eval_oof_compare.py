"""Paired patient-level statistical comparison on official TriALS `per_case_metrics.csv`.

Computes exact mean DSC difference, 95% paired bootstrap confidence interval (B=2000),
two-sided Wilcoxon signed-rank p-value, win/tie/loss counts, and empty venous-phase
case specificity (TriALS-29, 63, 68, 76, 79, 95) between a reference run and one or
more candidate runs.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List

import numpy as np

from trials_g02.eval.diagnostics import paired_bootstrap_ci

EMPTY_CASES = ("TriALS-29", "TriALS-63", "TriALS-68", "TriALS-76", "TriALS-79", "TriALS-95")


def load_per_case_dsc(metrics_dir: Path) -> Dict[str, float]:
    """Read official `per_case_metrics.csv` (`Image_gt`, `DSC`) emitted by `evaluate.py`."""
    p = metrics_dir / "per_case_metrics.csv"
    if not p.exists():
        raise FileNotFoundError(f"Missing official per_case_metrics.csv in {metrics_dir}")
    out: Dict[str, float] = {}
    with p.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            cid = (row.get("Image_gt") or "").strip().replace(".nii.gz", "")
            if not cid:
                continue
            val = row.get("DSC", "")
            if val not in ("", None, "nan", "NaN"):
                out[cid] = float(val)
    if not out:
        raise ValueError(f"No valid (Image_gt, DSC) rows found in {p}")
    return out


def compare_pair(
    ref_map: Dict[str, float],
    cand_map: Dict[str, float],
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, object]:
    common = sorted(set(ref_map) & set(cand_map))
    if not common:
        raise ValueError("No overlapping case IDs between reference and candidate.")
    a = np.array([ref_map[c] for c in common], dtype=np.float64)
    b = np.array([cand_map[c] for c in common], dtype=np.float64)
    diff = b - a
    stats = paired_bootstrap_ci(a, b, n_boot=n_boot, seed=seed)
    empty_present = [c for c in EMPTY_CASES if c in common]
    return {
        "n_cases": int(stats["n_cases"]),
        "ref_mean": float(stats["baseline_mean"]),
        "cand_mean": float(stats["proposed_mean"]),
        "delta_mean": float(stats["mean_diff"]),
        "bootstrap_95ci": [float(stats["ci95_low"]), float(stats["ci95_high"])],
        "wilcoxon_p": float(stats["wilcoxon_p"]),
        "wins": int((diff > 1e-6).sum()),
        "ties": int((np.abs(diff) <= 1e-6).sum()),
        "losses": int((diff < -1e-6).sum()),
        "empty_ref_ok": sum(1 for c in empty_present if ref_map[c] >= 0.999),
        "empty_cand_ok": sum(1 for c in empty_present if cand_map[c] >= 0.999),
        "empty_total": len(empty_present),
        "empty_detail": {c: [ref_map[c], cand_map[c]] for c in empty_present},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Paired bootstrap + Wilcoxon test on official metrics dirs.")
    parser.add_argument("--ref", type=Path, required=True, help="Reference official metrics directory")
    parser.add_argument("--ref-name", type=str, default="ref")
    parser.add_argument("--cands", type=Path, nargs="+", required=True, help="Candidate official metrics directories")
    parser.add_argument("--cand-names", type=str, nargs="*", default=None)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    ref_map = load_per_case_dsc(args.ref)
    names: List[str] = (
        args.cand_names if args.cand_names and len(args.cand_names) == len(args.cands) else [str(p) for p in args.cands]
    )

    results: Dict[str, object] = {"ref_name": args.ref_name, "ref_dir": str(args.ref), "comparisons": {}}
    print(f"| Candidate vs `{args.ref_name}` | N | Ref | Cand | Delta | 95% Boot CI | Wilcoxon p | W/T/L | Empty OK |")
    print("| :--- | ---: | ---: | ---: | ---: | :---: | ---: | :---: | :---: |")
    for name, cdir in zip(names, args.cands):
        cmap = load_per_case_dsc(cdir)
        res = compare_pair(ref_map, cmap, n_boot=args.n_boot)
        results["comparisons"][name] = res
        lo, hi = res["bootstrap_95ci"]
        print(
            f"| `{name}` | {res['n_cases']} | {res['ref_mean']:.4f} | {res['cand_mean']:.4f} | "
            f"{res['delta_mean']:+.4f} | [{lo:+.4f}, {hi:+.4f}] | {res['wilcoxon_p']:.4g} | "
            f"{res['wins']}/{res['ties']}/{res['losses']} | {res['empty_cand_ok']}/{res['empty_total']} |"
        )

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
