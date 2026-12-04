#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"

# OPTIONAL Track B Script — Run ONLY after TA confirms open-source liver ROI /
# public 3D foundation pretrained weights are permitted.
#
# Subcommand `liver`: Extracts fast TotalSegmentator liver masks -> prepares Dataset503 (MW + Liver SDM)
# Subcommand `nnfoundation`: Downloads & preprocesses MIC-DKFZ/nnFoundationCNN (ResEnc-L) for fine-tuning
MODE="${1:-help}"

case "$MODE" in
  liver)
    LIVER_DIR="$TRIALS_WORK_DIR/liver_masks"
    mkdir -p "$LIVER_DIR"
    echo "[Track B] Extracting fast liver masks with TotalSegmentator (--roi_subset liver --fast)..."
    python -c "
from pathlib import Path
from trials_g02.data.audit import discover_cases
from trials_g02.data.liver_roi import run_totalsegmentator_liver
root = Path('$TRIALS_DATA_DIR')
out = Path('$LIVER_DIR')
for cid in discover_cases(root):
    dst = out / f'{cid}.nii.gz'
    if not dst.exists():
        run_totalsegmentator_liver(root / 'imagesTr' / cid / f'{cid}_venous.nii.gz', dst, fast=True)
"
    python -m trials_g02.data.prepare_nnunet \
      --trials-dir "$TRIALS_DATA_DIR" \
      --nnunet-raw "$nnUNet_raw" \
      --mode multiwindow_liver \
      --liver-mask-dir "$LIVER_DIR" \
      --crop-liver --margin-mm 15.0
    nnUNetv2_plan_and_preprocess -d 503 -c 3d_fullres -pl nnUNetPlannerResEncM
    cp "$REPO_ROOT/artifacts/splits_5fold.json" "$nnUNet_preprocessed/Dataset503_TriALS_Venous_MW_LiverSDM/splits_final.json"
    ;;
  nnfoundation)
    export nnssl_pretrained_models="$TRIALS_WORK_DIR/pretrained_models"
    mkdir -p "$nnssl_pretrained_models"
    echo "[Track B] Preparing Dataset501 for MIC-DKFZ/nnFoundationCNN (ResEnc-L, CC-BY-SA-4.0)..."
    nnUNetv2_preprocess_like_nnssl \
      -d 501 \
      -n nnFoundationCNN \
      -pc https://huggingface.co/MIC-DKFZ/nnFoundationCNN \
      -am like_pretrained
    cp "$REPO_ROOT/artifacts/splits_5fold.json" "$nnUNet_preprocessed/Dataset501_TriALS_Venous/splits_final.json"
    echo "[Track B] Ready! Fine-tune Fold 0 with:"
    echo "  nnUNetv2_train 501 3d_fullres 0 -tr nnUNetTrainer_TriALS_InstVolBlob_FT250ep -p nnssl_nnFoundationCNN --npz"
    ;;
  *)
    echo "Usage: bash scripts/08_track_b_pretrain.sh [liver|nnfoundation]"
    exit 1
    ;;
esac
