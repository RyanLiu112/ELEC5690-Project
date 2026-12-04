#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"

# Cross-center OOD Stress Test: Train exclusively on Egypt (60) -> Test unseen on China (20).
# Uses separate preprocessed copy / splits_final.json backup so main 5-fold CV is untouched.
#
# Usage:
#   bash scripts/06_run_loco_ood.sh B1
#   bash scripts/06_run_loco_ood.sh M3
EXP="${1:-M3}"
DRY_RUN="${DRY_RUN:-0}"

read -r ds_id ds_name plans cfg trainer < <(
  python -c "
import json
d = json.load(open('$REPO_ROOT/configs/experiments.json'))['experiments']['$EXP']
print(d['dataset_id'], d['dataset_name'], d['plans'], d['config'], d['trainer'])
"
)

# Use isolated results folder for LOCO so it never overwrites 5-fold CV fold_0 checkpoints!
export nnUNet_results="$TRIALS_WORK_DIR/nnUNet_results_loco"
mkdir -p "$nnUNet_results"

PREP_DIR="$nnUNet_preprocessed/$ds_name"
BACKUP="$PREP_DIR/splits_final.json.5fold.bak"
if [[ "$DRY_RUN" != "1" ]]; then
  cp "$PREP_DIR/splits_final.json" "$BACKUP"
  trap 'mv -f "$BACKUP" "$PREP_DIR/splits_final.json"' EXIT
  cp "$REPO_ROOT/artifacts/splits_loco_egypt2china.json" "$PREP_DIR/splits_final.json"
fi

cmd=(nnUNetv2_train "$ds_id" "$cfg" 0 -tr "$trainer" -p "$plans" --npz)
echo "[LOCO OOD Egypt(60)->China(20) | $EXP] ${cmd[*]}"
if [[ "$DRY_RUN" != "1" ]]; then
  "${cmd[@]}"
  python -m trials_g02.eval.official_eval \
    --splits-json "$REPO_ROOT/artifacts/splits_loco_egypt2china.json" \
    --fold 0 \
    --pred-dir "$nnUNet_results/$ds_name/${trainer}__${plans}__${cfg}/fold_0/validation" \
    --gt-dir "$nnUNet_raw/$ds_name/labelsTr" \
    --metrics-dir "$TRIALS_WORK_DIR/eval_loco/$EXP"
fi
