"""Restore liver-cropped nnU-Net validation predictions (.nii.gz and .npz) to full native CT grid.

Guarantees 100% apples-to-apples evaluation against full-volume native labels using
unmodified official `vendor/trials_eval/evaluate.py` (any lesion outside the liver crop
remains penalized as a false negative).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np

from trials_g02.data.liver_roi import uncrop_from_bbox
from trials_g02.postprocess.calibrate import load_prob_volume


def main() -> None:
    parser = argparse.ArgumentParser(description="Uncrop liver-ROI validation masks/probs to native grid.")
    parser.add_argument("--src-dir", type=Path, required=True, help="Cropped nnU-Net validation dir.")
    parser.add_argument("--bbox-json", type=Path, required=True, help="liver_bboxes.json from prepare_nnunet.")
    parser.add_argument("--native-gt-dir", type=Path, required=True, help="Full-volume Dataset501/labelsTr.")
    parser.add_argument("--out-dir", type=Path, required=True, help="Destination native-grid validation dir.")
    args = parser.parse_args()

    bboxes = json.loads(args.bbox_json.read_text(encoding="utf-8"))
    args.out_dir.mkdir(parents=True, exist_ok=True)

    nii_files = sorted(args.src_dir.glob("*.nii.gz"))
    if not nii_files:
        raise FileNotFoundError(f"No .nii.gz predictions found in {args.src_dir}")

    for idx, nf in enumerate(nii_files, start=1):
        cid = nf.name.replace(".nii.gz", "")
        if cid not in bboxes:
            raise KeyError(f"Missing bbox entry for {cid} in {args.bbox_json}")
        meta = bboxes[cid]
        full_shape = tuple(int(v) for v in meta["full_shape"])
        bb = tuple(slice(int(pair[0]), int(pair[1])) for pair in meta["bbox"])

        ref_gt = nib.load(str(args.native_gt_dir / f"{cid}.nii.gz"))
        assert tuple(ref_gt.shape[:3]) == full_shape, f"{cid}: shape {ref_gt.shape} != {full_shape}"

        crop_mask = (np.asarray(nib.load(str(nf)).dataobj) > 0).astype(np.uint8)
        full_mask = uncrop_from_bbox(crop_mask, full_shape, bb)  # type: ignore[arg-type]
        hdr = ref_gt.header.copy()
        hdr.set_data_dtype(np.uint8)
        nib.save(nib.Nifti1Image(full_mask, ref_gt.affine, hdr), str(args.out_dir / f"{cid}.nii.gz"))

        npz_src = args.src_dir / f"{cid}.npz"
        if npz_src.exists():
            # load_prob_volume returns (X, Y, Z) matching nibabel layout
            crop_prob = load_prob_volume(npz_src)
            full_prob = uncrop_from_bbox(crop_prob.astype(np.float16), full_shape, bb)  # type: ignore[arg-type]
            # Persist in nnU-Net (Z, Y, X) fp16 convention so load_prob_volume reads seamlessly
            np.savez_compressed(
                str(args.out_dir / f"{cid}.npz"),
                probabilities=np.transpose(full_prob, (2, 1, 0)),
            )

        if idx % 10 == 0 or idx == len(nii_files):
            print(f"[Uncrop] Restored {idx}/{len(nii_files)} cases -> {args.out_dir}", flush=True)

    summary_src = args.src_dir / "summary.json"
    if summary_src.exists():
        (args.out_dir / "summary.json").write_text(summary_src.read_text(encoding="utf-8"), encoding="utf-8")


if __name__ == "__main__":
    main()
