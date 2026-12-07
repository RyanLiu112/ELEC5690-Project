#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"

# Usage:
#   bash scripts/02_prepare_nnunet.sh raw          # Prepare Dataset501 (B0 / B1)
#   bash scripts/02_prepare_nnunet.sh multiwindow  # Prepare Dataset502 (M1 - M4)
#   bash scripts/02_prepare_nnunet.sh both         # Prepare both (default)
MODE="${1:-both}"
PREP_WORKERS="${PREP_WORKERS:-16}"
NNUNET_NP_RAW="${NNUNET_NP_RAW:-16}"
NNUNET_NP_MW="${NNUNET_NP_MW:-12}"

prepare_one() {
  local m="$1"
  local ds_id="$2"
  local ds_name="$3"
  local np="$4"

  echo "[Stage 2] Preparing $ds_name ($m, workers=$PREP_WORKERS)..."
  python -m trials_g02.data.prepare_nnunet \
    --trials-dir "$TRIALS_DATA_DIR" \
    --nnunet-raw "$nnUNet_raw" \
    --mode "$m" \
    --workers "$PREP_WORKERS"

  if [[ "$m" == "raw" ]]; then
    echo "[Stage 2] Running nnUNetv2_plan_and_preprocess for Dataset $ds_id (PlainConv + ResEnc-M, np=$np)..."
    if [[ ! -f "$nnUNet_preprocessed/$ds_name/.done_nnUNetPlans" ]]; then
      nnUNetv2_plan_and_preprocess -d "$ds_id" -c 3d_fullres -np "$np" --verify_dataset_integrity
      touch "$nnUNet_preprocessed/$ds_name/.done_nnUNetPlans"
    else
      echo "[Stage 2] Skipping PlainConv preprocessing (marker present)."
    fi
    if [[ ! -f "$nnUNet_preprocessed/$ds_name/.done_nnUNetResEncUNetMPlans" ]]; then
      nnUNetv2_plan_and_preprocess -d "$ds_id" -c 3d_fullres -np "$np" -pl nnUNetPlannerResEncM
      touch "$nnUNet_preprocessed/$ds_name/.done_nnUNetResEncUNetMPlans"
    else
      echo "[Stage 2] Skipping ResEnc-M preprocessing (marker present)."
    fi
  else
    echo "[Stage 2] Running nnUNetv2_plan_and_preprocess for Dataset $ds_id (ResEnc-M, np=$np)..."
    if [[ ! -f "$nnUNet_preprocessed/$ds_name/.done_nnUNetResEncUNetMPlans" ]]; then
      nnUNetv2_plan_and_preprocess -d "$ds_id" -c 3d_fullres -np "$np" --verify_dataset_integrity -pl nnUNetPlannerResEncM
      touch "$nnUNet_preprocessed/$ds_name/.done_nnUNetResEncUNetMPlans"
    else
      echo "[Stage 2] Skipping ResEnc-M preprocessing (marker present)."
    fi
  fi

  echo "[Stage 2] Injecting frozen stratified 5-fold splits into $nnUNet_preprocessed/$ds_name/splits_final.json"
  cp "$REPO_ROOT/artifacts/splits_5fold.json" "$nnUNet_preprocessed/$ds_name/splits_final.json"
}

if [[ "$MODE" == "raw" || "$MODE" == "both" ]]; then
  prepare_one "raw" 501 "Dataset501_TriALS_Venous" "$NNUNET_NP_RAW"
fi
if [[ "$MODE" == "multiwindow" || "$MODE" == "both" ]]; then
  prepare_one "multiwindow" 502 "Dataset502_TriALS_Venous_MW" "$NNUNET_NP_MW"
fi
