"""Leak-free patient-level splits for TriALS Task 1.

Generates:
1. Stratified 5-Fold CV (`splits_5fold.json`, nnU-Net native format):
   Exact 64 train / 16 val per fold (12 Egypt + 4 China in every single fold!),
   balanced across empty-venous cases, small-lesion cases (<1000 mm^3), and
   total lesion burden.
2. Cross-Center LOCO OOD Split (`splits_loco_egypt2china.json`):
   Train exclusively on Egypt (60 cases) -> Evaluate unseen on China (20 cases).
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

import numpy as np


def load_manifest(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append(
                {
                    "case_id": r["case_id"],
                    "center": r["center"],
                    "num_lesions": int(r["num_lesions"]),
                    "total_lesion_mm3": float(r["total_lesion_mm3"]),
                    "has_small_lt100": int(r["has_small_lt100"]),
                    "has_small_lt1000": int(r["has_small_lt1000"]),
                }
            )
    return rows


def _tier_rank(row: Dict[str, Any]) -> int:
    if row["num_lesions"] == 0:
        return 0
    if row["has_small_lt100"] == 1:
        return 1
    if row["has_small_lt1000"] == 1:
        return 2
    return 3


def _case_sort_key(cid: str) -> int:
    return int(cid.split("-")[1])


def build_stratified_5fold(rows: List[Dict[str, Any]], n_splits: int = 5, seed: int = 42) -> List[Dict[str, List[str]]]:
    """Deterministic stratified K-fold guaranteeing exact per-center counts per fold."""
    rng = np.random.default_rng(seed)
    by_center: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_center[r["center"]].append(r)

    fold_val: List[List[str]] = [[] for _ in range(n_splits)]
    for center in sorted(by_center.keys()):
        # Sort patients within each center by (tier, total_lesion_mm3, case_id)
        # then deal in shuffled blocks of n_splits -> guarantees exact 12 Egypt & 4 China per fold!
        ordered = sorted(
            by_center[center],
            key=lambda x: (_tier_rank(x), x["total_lesion_mm3"], _case_sort_key(x["case_id"])),
        )
        for start in range(0, len(ordered), n_splits):
            block = ordered[start : start + n_splits]
            perm = rng.permutation(n_splits)
            for idx, item in enumerate(block):
                fold_val[int(perm[idx])].append(item["case_id"])

    all_ids = {r["case_id"] for r in rows}
    splits: List[Dict[str, List[str]]] = []
    for f in range(n_splits):
        val_ids = sorted(fold_val[f], key=_case_sort_key)
        train_ids = sorted(all_ids - set(val_ids), key=_case_sort_key)
        splits.append({"train": train_ids, "val": val_ids})

    seen = [cid for s in splits for cid in s["val"]]
    assert len(seen) == len(all_ids) and set(seen) == all_ids, "5-fold val sets must partition all cases."
    for s in splits:
        assert set(s["train"]).isdisjoint(set(s["val"])), "Train/val leakage detected."
    return splits


def build_loco_egypt2china(rows: List[Dict[str, Any]]) -> List[Dict[str, List[str]]]:
    """Single-fold OOD stress test: train Egypt (60) -> evaluate unseen China (20)."""
    egypt = sorted([r["case_id"] for r in rows if r["center"] == "egypt"], key=_case_sort_key)
    china = sorted([r["case_id"] for r in rows if r["center"] == "china"], key=_case_sort_key)
    return [{"train": egypt, "val": china}]


def summarize_splits(rows: List[Dict[str, Any]], splits: List[Dict[str, List[str]]]) -> List[Dict[str, int]]:
    by_id = {r["case_id"]: r for r in rows}
    out = []
    for i, s in enumerate(splits):
        val = [by_id[cid] for cid in s["val"]]
        out.append(
            {
                "fold": i,
                "n_train": len(s["train"]),
                "n_val": len(s["val"]),
                "val_egypt": sum(1 for x in val if x["center"] == "egypt"),
                "val_china": sum(1 for x in val if x["center"] == "china"),
                "val_empty": sum(1 for x in val if x["num_lesions"] == 0),
                "val_lesions": sum(x["num_lesions"] for x in val),
                "val_cases_small_lt1000": sum(x["has_small_lt1000"] for x in val),
                "val_cases_small_lt100": sum(x["has_small_lt100"] for x in val),
            }
        )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate frozen 5-fold CV and LOCO OOD splits.")
    parser.add_argument("--manifest", type=Path, required=True, help="Path to dataset_manifest.csv from audit.py.")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for split JSON files.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows = load_manifest(args.manifest)

    splits_5f = build_stratified_5fold(rows, n_splits=5, seed=args.seed)
    splits_loco = build_loco_egypt2china(rows)

    with open(args.out_dir / "splits_5fold.json", "w", encoding="utf-8") as f:
        json.dump(splits_5f, f, indent=2)
    with open(args.out_dir / "splits_loco_egypt2china.json", "w", encoding="utf-8") as f:
        json.dump(splits_loco, f, indent=2)

    summary = {
        "seed": args.seed,
        "five_fold": summarize_splits(rows, splits_5f),
        "loco_egypt2china": summarize_splits(rows, splits_loco),
    }
    with open(args.out_dir / "splits_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
