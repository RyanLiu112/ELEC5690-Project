#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"

# Usage:
#   bash scripts/02_prepare_nnunet.sh raw          # Prepare Dataset501 (B0 / B1)
#   bash scripts/02_prepare_nnunet.sh multiwindow  # Prepare Dataset502 (M1 - M4)
#   bash scripts/02_prepare_nnunet.sh both         # Prepare both (default)
MODE="${1:-both}"

prepare_one() {
  local m="$1"
  local ds_id="$2"
  local ds_name="$3"

  echo "[Stage 2] Preparing $ds_name ($m)..."
  python -m trials_g02.data.prepare_nnunet \
    --trials-dir "$TRIALS_DATA_DIR" \
    --nnunet-raw "$nnUNet_raw" \
    --mode "$m"

  echo "[Stage 2] Running nnUNetv2_plan_and_preprocess for Dataset $ds_id (PlainConv + ResEnc-M)..."
  nnUNetv2_plan_and_preprocess -d "$ds_id" -c 3d_fullres --verify_dataset_integrity
  nnUNetv2_plan_and_preprocess -d "$ds_id" -c 3d_fullres -pl nnUNetPlannerResEncM

  echo "[Stage 2] Injecting frozen stratified 5-fold splits into $nnUNet_preprocessed/$ds_name/splits_final.json"
  cp "$REPO_ROOT/artifacts/splits_5fold.json" "$nnUNet_preprocessed/$ds_name/splits_final.json"
}

if [[ "$MODE" == "raw" || "$MODE" == "both" ]]; then
  prepare_one "raw" 501 "Dataset501_TriALS_Venous"
fi
if [[ "$MODE" == "multiwindow" || "$MODE" == "both" ]]; then
  prepare_one "multiwindow" 502 "Dataset502_TriALS_Venous_MW"
fi
