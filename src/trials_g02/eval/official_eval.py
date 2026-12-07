"""Strict wrapper around the UNMODIFIED official TriALS `evaluate.py`.

Why this wrapper is essential:
- Official `evaluate.py` silently skips missing prediction files (`if os.path.exists(pm_path):`).
- Official `evaluate.py` does not reject non-binary values (e.g., class `2` left over from template bug).
- This wrapper enforces 100% ID coverage, exact shape/affine alignment, and strict {0, 1} values
  BEFORE invoking `vendor/trials_eval/evaluate.py` untouched, then parses the exact 6 course metrics.
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import nibabel as nib
import numpy as np

# Exact six lesion-level metrics ranked in ELEC5690 Section D
RANKED_METRICS: Tuple[str, ...] = (
    "lesion_dice_per_case",
    "lesion_dice",
    "lesion_precision",
    "lesion_precision_greater_zero",
    "lesion_recall",
    "lesion_recall_greater_zero",
)


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def verify_prediction_set(
    case_ids: Sequence[str],
    pred_dir: Path,
    gt_dir: Path,
    affine_atol: float = 1e-3,
) -> None:
    """Fail loudly if any case is missing, geometrically misaligned, or non-binary."""
    if not case_ids:
        raise ValueError("case_ids must not be empty.")
    errors: List[str] = []
    for cid in case_ids:
        gt_path = gt_dir / f"{cid}.nii.gz"
        pm_path = pred_dir / f"{cid}.nii.gz"
        if not gt_path.exists():
            errors.append(f"Missing GT mask: {gt_path}")
            continue
        if not pm_path.exists():
            errors.append(f"Missing prediction mask: {pm_path}")
            continue

        gt = nib.load(str(gt_path))
        pm = nib.load(str(pm_path))
        if gt.shape != pm.shape:
            errors.append(f"{cid}: shape mismatch pred={pm.shape} vs gt={gt.shape}")
        if not np.allclose(gt.affine, pm.affine, atol=affine_atol):
            max_diff = float(np.max(np.abs(gt.affine - pm.affine)))
            errors.append(f"{cid}: affine mismatch max_diff={max_diff:.5f}")

        pm_arr = np.asarray(pm.dataobj)
        unique_vals = set(np.unique(pm_arr).tolist())
        if not unique_vals.issubset({0, 1, 0.0, 1.0}):
            errors.append(f"{cid}: non-binary prediction values {sorted(unique_vals)} (expected subset of {{0, 1}})")

    if errors:
        raise ValueError("Pre-flight evaluation verification failed:\n  - " + "\n  - ".join(errors))


def parse_official_metrics_csv(metrics_csv: Path) -> Dict[str, float]:
    """Parse `metrics.csv` produced by official `evaluate.py`."""
    all_metrics: Dict[str, float] = {}
    with open(metrics_csv, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            all_metrics[row["Metric"].strip()] = float(row["Value"])

    missing = [m for m in RANKED_METRICS if m not in all_metrics]
    if missing:
        raise KeyError(f"Official metrics.csv missing required metrics: {missing}")
    return {m: all_metrics[m] for m in RANKED_METRICS}


def run_official_eval(
    case_ids: Sequence[str],
    pred_dir: Path,
    gt_dir: Path,
    metrics_dir: Path,
    eval_script: Path | None = None,
    skip_preflight: bool = False,
) -> Dict[str, float]:
    """Run unmodified official TriALS `evaluate.py` and return the 6 ranked course metrics."""
    if not skip_preflight:
        verify_prediction_set(case_ids, pred_dir, gt_dir)

    metrics_dir.mkdir(parents=True, exist_ok=True)
    ids_csv = metrics_dir / "eval_ids.csv"
    with open(ids_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        for cid in case_ids:
            writer.writerow([cid])

    script_path = eval_script or (_repo_root() / "vendor" / "trials_eval" / "evaluate.py")
    if not script_path.exists():
        raise FileNotFoundError(f"Official evaluate.py not found at {script_path}")

    # Compatibility shim allowing unmodified official `vendor/trials_eval/evaluate.py`
    # (which calls legacy `scipy.array` in `helpers/surface.py` and `scipy.ndimage.measurements`)
    # to run cleanly on modern SciPy (1.14.1+ / 1.15+) without altering a single byte of official code.
    shim = (
        "import runpy, sys, numpy as np, scipy, scipy.ndimage as _ndi; "
        "scipy.array = getattr(scipy, 'array', np.array); "
        "scipy.asarray = getattr(scipy, 'asarray', np.asarray); "
        "scipy.zeros = getattr(scipy, 'zeros', np.zeros); "
        "scipy.ones = getattr(scipy, 'ones', np.ones); "
        "sys.modules.setdefault('scipy.ndimage.measurements', _ndi); "
        "sys.modules.setdefault('scipy.ndimage.morphology', _ndi); "
        "sys.path.insert(0, sys.argv[1]); "
        "sys.argv = sys.argv[2:]; "
        "runpy.run_path(sys.argv[0], run_name='__main__')"
    )
    cmd = [
        sys.executable,
        "-c",
        shim,
        str(script_path.parent),
        str(script_path),
        str(ids_csv),
        str(pred_dir),
        str(gt_dir),
        str(metrics_dir),
    ]
    proc = subprocess.run(cmd, cwd=str(script_path.parent), capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Official evaluate.py failed (exit {proc.returncode}).\n"
            f"Tip: official evaluate.py requires `medpy` and `scipy<1.15` (e.g. scipy==1.14.1).\n"
            f"STDERR:\n{proc.stderr}\nSTDOUT:\n{proc.stdout}"
        )

    ranked = parse_official_metrics_csv(metrics_dir / "metrics.csv")
    # Verify per_case_metrics.csv actually evaluated 100% of requested cases
    with open(metrics_dir / "per_case_metrics.csv", "r", encoding="utf-8") as f:
        n_rows = sum(1 for _ in csv.DictReader(f))
    if n_rows != len(case_ids):
        raise RuntimeError(f"Coverage mismatch: requested {len(case_ids)} cases, evaluate.py wrote {n_rows} rows.")

    with open(metrics_dir / "ranked_6_metrics.json", "w", encoding="utf-8") as f:
        json.dump(ranked, f, indent=2)
    return ranked


def compute_course_ranks(method_metrics: Dict[str, Dict[str, float]]) -> Dict[str, Dict[str, float]]:
    """Compute exact course ranking (mean of 6 per-metric ranks) across multiple candidate methods."""
    names = list(method_metrics.keys())
    n = len(names)
    if n == 0:
        return {}
    rank_matrix = np.zeros((n, len(RANKED_METRICS)), dtype=np.float64)
    for j, m in enumerate(RANKED_METRICS):
        vals = np.array([method_metrics[name][m] for name in names], dtype=np.float64)
        # Average rank for ties (higher value = rank 1)
        for i, v in enumerate(vals):
            better = int(np.sum(vals > v))
            tied = int(np.sum(vals == v))
            rank_matrix[i, j] = better + (tied + 1) / 2.0

    summary: Dict[str, Dict[str, float]] = {}
    for i, name in enumerate(names):
        summary[name] = {
            **{m: round(method_metrics[name][m], 4) for m in RANKED_METRICS},
            "mean_rank": round(float(rank_matrix[i].mean()), 3),
        }
    return dict(sorted(summary.items(), key=lambda kv: kv[1]["mean_rank"]))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run strict official TriALS 6-metric evaluation.")
    parser.add_argument("--ids-csv", type=Path, default=None, help="Headerless 1-col CSV of case IDs.")
    parser.add_argument("--splits-json", type=Path, default=None, help="Optional splits JSON (evaluates all val IDs or --fold).")
    parser.add_argument("--fold", type=int, default=None, help="Specific fold index when using --splits-json.")
    parser.add_argument("--pred-dir", type=Path, required=True)
    parser.add_argument("--gt-dir", type=Path, required=True)
    parser.add_argument("--metrics-dir", type=Path, required=True)
    args = parser.parse_args()

    if args.ids_csv is not None:
        with open(args.ids_csv, "r", encoding="utf-8") as f:
            case_ids = [row[0].strip() for row in csv.reader(f) if row and row[0].strip()]
    elif args.splits_json is not None:
        with open(args.splits_json, "r", encoding="utf-8") as f:
            splits = json.load(f)
        if args.fold is not None:
            case_ids = splits[args.fold]["val"]
        else:
            case_ids = [cid for sp in splits for cid in sp["val"]]
    else:
        raise ValueError("Provide either --ids-csv or --splits-json.")

    ranked = run_official_eval(case_ids, args.pred_dir, args.gt_dir, args.metrics_dir)
    print(json.dumps(ranked, indent=2))


if __name__ == "__main__":
    main()
