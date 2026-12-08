#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"

# Collects 5-fold OOF validation predictions & probabilities from nnUNet_results
# (via symlinks to avoid duplicating multi-GB .npz files on ByteNAS), runs official
# TriALS evaluate.py (raw argmax), runs leak-free Nested 5-Fold CV 3D Hysteresis v2 & v3
# calibration, computes size-stratified & per-center diagnostics, and logs FP anatomy.
#
# Usage:
#   bash scripts/05_eval_and_calibrate.sh M3
#   WORKERS=16 bash scripts/05_eval_and_calibrate.sh M5_ResEncL_raw_b025
EXP="${1:-M4}"
WORKERS="${WORKERS:-16}"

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

echo "[Stage 5 | $EXP] Symlinking 5-fold OOF predictions & probability maps from $MODEL_DIR..."
for fold in 0 1 2 3 4; do
  vdir="$MODEL_DIR/fold_${fold}/validation"
  if [[ ! -f "$vdir/summary.json" ]]; then
    echo "ERROR: Missing completed validation folder $vdir (finish all 5 folds with --npz first)." >&2
    exit 1
  fi
  for f in "$vdir"/*.nii.gz; do
    [[ -e "$f" ]] && ln -sfn "$f" "$OOF_RAW/$(basename "$f")"
  done
  for f in "$vdir"/*.npz; do
    [[ -e "$f" ]] && ln -sfn "$f" "$OOF_PROBS/$(basename "$f")"
  done
done
echo "[Stage 5 | $EXP] Linked $(ls -1 "$OOF_RAW"/*.nii.gz | wc -l) .nii.gz and $(ls -1 "$OOF_PROBS"/*.npz 2>/dev/null | wc -l) .npz OOF files."

if [[ ! -f "$EVAL_OUT/official_raw/metrics.csv" ]]; then
  echo "[Stage 5 | $EXP] 1) Official TriALS 6-metric eval (raw argmax, 80 OOF cases)..."
  python -m trials_g02.eval.official_eval \
    --splits-json "$REPO_ROOT/artifacts/splits_5fold.json" \
    --pred-dir "$OOF_RAW" \
    --gt-dir "$GT_DIR" \
    --metrics-dir "$EVAL_OUT/official_raw"
fi

if [[ ! -f "$EVAL_OUT/diagnostics_raw/diagnostics_summary.json" ]]; then
  python -m trials_g02.eval.diagnostics \
    --splits-json "$REPO_ROOT/artifacts/splits_5fold.json" \
    --pred-dir "$OOF_RAW" \
    --gt-dir "$GT_DIR" \
    --out-dir "$EVAL_OUT/diagnostics_raw"
fi

if [[ ! -f "$EVAL_OUT/fp_analysis.json" ]]; then
  python "$REPO_ROOT/scripts/analyze_fps.py" \
    --splits-json "$REPO_ROOT/artifacts/splits_5fold.json" \
    --prob-dir "$OOF_PROBS" \
    --gt-dir "$GT_DIR" \
    --out "$EVAL_OUT/fp_analysis.json" || true
fi

for preset in v2 v3; do
  cal_dir="$EVAL_OUT/calibrated_${preset}"
  if [[ ! -f "$cal_dir/nested_oof_official_metrics/metrics.csv" ]]; then
    echo "[Stage 5 | $EXP] 2) Leak-free Nested 5-Fold CV 3D Hysteresis ($preset, 80 OOF cases, workers=$WORKERS)..."
    python -m trials_g02.postprocess.calibrate \
      --splits "$REPO_ROOT/artifacts/splits_5fold.json" \
      --grid-preset "$preset" \
      --workers "$WORKERS" \
      --prob-dir "$OOF_PROBS" \
      --gt-dir "$GT_DIR" \
      --out-dir "$cal_dir"
    python -m trials_g02.eval.diagnostics \
      --splits-json "$REPO_ROOT/artifacts/splits_5fold.json" \
      --pred-dir "$cal_dir/nested_oof_predictions" \
      --gt-dir "$GT_DIR" \
      --out-dir "$EVAL_OUT/diagnostics_calibrated_${preset}"
  fi
done

echo "[Stage 5 | $EXP] Complete! Results saved under $EVAL_OUT"
