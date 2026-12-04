#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"

# Collects 5-fold OOF validation predictions & probabilities from nnUNet_results,
# runs official TriALS evaluate.py (raw argmax), runs leak-free Nested-CV hysteresis
# calibration, and computes lesion-size stratified & per-center diagnostics.
#
# Usage:
#   bash scripts/05_eval_and_calibrate.sh M4
EXP="${1:-M4}"

read -r ds_name plans cfg trainer < <(
  python -c "
import json
d = json.load(open('$REPO_ROOT/configs/experiments.json'))['experiments']['$EXP']
print(d['dataset_name'], d['plans'], d['config'], d['trainer'])
"
)

MODEL_DIR="$nnUNet_results/$ds_name/${trainer}__${plans}__${cfg}"
GT_DIR="$nnUNet_raw/$ds_name/labelsTr"
EVAL_OUT="$TRIALS_WORK_DIR/eval/$EXP"
OOF_RAW="$EVAL_OUT/oof_raw_preds"
OOF_PROBS="$EVAL_OUT/oof_probs"

mkdir -p "$OOF_RAW" "$OOF_PROBS"

echo "[Stage 5] Gathering 5-fold OOF predictions & probability maps from $MODEL_DIR..."
for fold in 0 1 2 3 4; do
  vdir="$MODEL_DIR/fold_${fold}/validation"
  if [[ ! -d "$vdir" ]]; then
    echo "ERROR: Missing validation folder $vdir (finish all 5 folds with --npz first)." >&2
    exit 1
  fi
  cp -f "$vdir"/*.nii.gz "$OOF_RAW/"
  cp -f "$vdir"/*.npz "$OOF_PROBS/" 2>/dev/null || true
done

echo "[Stage 5] 1) Official TriALS 6-metric eval (raw argmax, 80 OOF cases)..."
python -m trials_g02.eval.official_eval \
  --splits-json "$REPO_ROOT/artifacts/splits_5fold.json" \
  --pred-dir "$OOF_RAW" \
  --gt-dir "$GT_DIR" \
  --metrics-dir "$EVAL_OUT/official_raw"

echo "[Stage 5] 2) Leak-free Nested 5-Fold CV 3D Hysteresis calibration..."
python -m trials_g02.postprocess.calibrate \
  --splits "$REPO_ROOT/artifacts/splits_5fold.json" \
  --prob-dir "$OOF_PROBS" \
  --gt-dir "$GT_DIR" \
  --out-dir "$EVAL_OUT/calibrated"

echo "[Stage 5] 3) Size-stratified & per-center diagnostics (raw vs calibrated)..."
python -m trials_g02.eval.diagnostics \
  --splits-json "$REPO_ROOT/artifacts/splits_5fold.json" \
  --pred-dir "$OOF_RAW" \
  --gt-dir "$GT_DIR" \
  --out-dir "$EVAL_OUT/diagnostics_raw"

python -m trials_g02.eval.diagnostics \
  --splits-json "$REPO_ROOT/artifacts/splits_5fold.json" \
  --pred-dir "$EVAL_OUT/calibrated/nested_oof_predictions" \
  --gt-dir "$GT_DIR" \
  --out-dir "$EVAL_OUT/diagnostics_calibrated"

echo "[Stage 5] Complete! Results saved under $EVAL_OUT"
