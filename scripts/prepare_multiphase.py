"""Prepare Tier-0 zero-external-data 4-phase auxiliary TriALS dataset (strictly patient-grouped!).

Dataset506_TriALS_4Phase_Raw uses symlinks (zero extra disk!) to include:
- All 4 CT phases (`venous`, `arterial`, `delayed`, `nocontrast`) with each phase's own
  visible annotation for every patient.
- A strictly patient-grouped `splits_final.json` derived from `artifacts/splits_5fold.json`:
  * Train split: ALL 4 phases of ONLY the 64 train patients (256 3D CT volumes = 4x data!).
  * Val split: STRICTLY `venous` phase ONLY of the 16 held-out val patients (`TriALS-<id>`),
    so ZERO non-venous phase of any val patient ever enters training and validation matches
    Task 1 official venous-only evaluation 1-to-1!
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Dict, List

PHASES = ("venous", "arterial", "delayed", "nocontrast")


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare patient-leak-free 4-phase TriALS dataset.")
    parser.add_argument("--trials-dir", type=Path, required=True, help="Read-only Dataset_TriALS directory.")
    parser.add_argument("--nnunet-raw", type=Path, required=True)
    parser.add_argument("--splits-json", type=Path, required=True, help="artifacts/splits_5fold.json")
    parser.add_argument("--phases", nargs="+", default=list(PHASES), choices=list(PHASES))
    parser.add_argument("--dataset-name", type=str, default="Dataset506_TriALS_4Phase_Raw")
    args = parser.parse_args()

    ds_dir = args.nnunet_raw / args.dataset_name
    img_tr = ds_dir / "imagesTr"
    lbl_tr = ds_dir / "labelsTr"
    img_tr.mkdir(parents=True, exist_ok=True)
    lbl_tr.mkdir(parents=True, exist_ok=True)

    base_splits: List[Dict[str, List[str]]] = json.loads(args.splits_json.read_text(encoding="utf-8"))
    all_patients = sorted({c for s in base_splits for c in s["train"] + s["val"]})

    total_entries = 0
    avail_by_patient: Dict[str, List[str]] = {}
    for cid in all_patients:
        avail_by_patient[cid] = []
        for ph in args.phases:
            src_im = args.trials_dir / "imagesTr" / cid / f"{cid}_{ph}.nii.gz"
            src_lb = args.trials_dir / "labelsTr" / cid / f"{cid}_{ph}.nii.gz"
            if not (src_im.exists() and src_lb.exists()):
                continue
            key = cid if ph == "venous" else f"{cid}__{ph}"
            dst_im = img_tr / f"{key}_0000.nii.gz"
            dst_lb = lbl_tr / f"{key}.nii.gz"
            if dst_im.is_symlink() or dst_im.exists():
                dst_im.unlink()
            if dst_lb.is_symlink() or dst_lb.exists():
                dst_lb.unlink()
            os.symlink(src_im.resolve(), dst_im)
            os.symlink(src_lb.resolve(), dst_lb)
            avail_by_patient[cid].append(key)
            total_entries += 1

    dataset_json = {
        "channel_names": {"0": "CT"},
        "labels": {"background": 0, "lesion": 1},
        "numTraining": total_entries,
        "file_ending": ".nii.gz",
        "overwrite_image_reader_writer": "SimpleITKIO",
    }
    (ds_dir / "dataset.json").write_text(json.dumps(dataset_json, indent=2), encoding="utf-8")

    mp_splits = []
    for fidx, sp in enumerate(base_splits):
        val_set = set(sp["val"])
        tr_keys = []
        for p in sp["train"]:
            assert p not in val_set, f"Leakage detected in fold {fidx}: {p}"
            tr_keys.extend(avail_by_patient[p])
        val_keys = list(sp["val"])  # Strictly venous-only!
        # Double-check zero patient overlap
        tr_patients = {k.split("__")[0] for k in tr_keys}
        assert tr_patients.isdisjoint(val_set), f"Patient overlap in fold {fidx}!"
        mp_splits.append({"train": tr_keys, "val": val_keys})

    (ds_dir / "splits_multiphase.json").write_text(json.dumps(mp_splits, indent=2), encoding="utf-8")
    print(
        f"[4Phase] Created {ds_dir}: {total_entries} symlinked volumes across {len(args.phases)} phases "
        f"(fold0 train={len(mp_splits[0]['train'])}, val={len(mp_splits[0]['val'])} venous-only).",
        flush=True,
    )


if __name__ == "__main__":
    main()
