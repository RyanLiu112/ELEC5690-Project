"""Official TriALS Docker entrypoint (Group02, bug-fixed & verified).

Fixes applied over raw xmed-lab/TriALS template:
1. Raises FileNotFoundError properly when an input NIfTI is missing.
2. Strips whitespace and skips blank lines in test.csv.
3. Asserts output mask is strictly binary uint8 {0, 1} with exact spatial shape.
"""

from __future__ import annotations

import csv
import os
import sys
import time
from os.path import join as osjoin

import numpy as np
from Model import MySegmentation
from nnunetv2.imageio.simpleitk_reader_writer import SimpleITKIO


def main() -> None:
    if len(sys.argv) != 4:
        raise RuntimeError(f"Expected 3 arguments (csv, input_dir, output_dir), got {len(sys.argv) - 1}.")

    test_csv_path, input_dir_path, output_dir_path = sys.argv[1], sys.argv[2], sys.argv[3]

    print("=" * 40)
    print("ELEC5690 Group02 — TriALS Task 1 Inference")
    print(f"  CSV   : {test_csv_path}")
    print(f"  Input : {input_dir_path}")
    print(f"  Output: {output_dir_path}")
    print("=" * 40)

    if not os.path.exists(test_csv_path):
        raise FileNotFoundError(f"Could not find CSV file: {test_csv_path}")
    if not os.path.isdir(input_dir_path):
        raise NotADirectoryError(f"Could not find input directory: {input_dir_path}")
    os.makedirs(output_dir_path, exist_ok=True)

    with open(test_csv_path, "r", encoding="utf-8") as csvfile:
        case_ids = [row[0].strip() for row in csv.reader(csvfile) if row and row[0].strip()]

    reader_writer = SimpleITKIO()
    model = MySegmentation()
    t_total = time.time()

    for idx, cid in enumerate(case_ids):
        input_image_path = osjoin(input_dir_path, f"{cid}_0000.nii.gz")
        if not os.path.exists(input_image_path):
            raise FileNotFoundError(f"Could not find input image at: {input_image_path}")

        t0 = time.time()
        image_np, properties = reader_writer.read_images([input_image_path])
        properties["source_image_path"] = input_image_path
        print(f"[{idx + 1:03d}/{len(case_ids):03d}] Segmenting {cid}_0000.nii.gz shape={image_np.shape} ...")

        pred_labels = model.process_image(image_np, properties)
        pred_labels = (pred_labels > 0).astype(np.uint8, copy=False)

        expected_shape = image_np.shape[1:]
        if pred_labels.shape != expected_shape:
            raise RuntimeError(f"{cid}: output shape {pred_labels.shape} != input shape {expected_shape}")

        out_path = osjoin(output_dir_path, f"{cid}.nii.gz")
        reader_writer.write_seg(pred_labels, out_path, properties)
        print(f"  -> Wrote {out_path} (fg_vox={int(pred_labels.sum())}, {time.time() - t0:.1f}s)")

    print(f"Finished {len(case_ids)} cases in {time.time() - t_total:.1f}s.")


if __name__ == "__main__":
    main()
