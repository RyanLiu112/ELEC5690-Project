#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"

# Full 5-fold CV training (saves OOF validation probability .npz for nested-CV calibration).
# Usage:
#   bash scripts/04_run_5fold.sh M4              # Run all 5 folds (0..4) for M4
#   FOLDS="0 1" bash scripts/04_run_5fold.sh M4  # Split folds across Runze & Yuxiao's GPUs!
EXP="${1:-M4}"
FOLDS="${FOLDS:-0 1 2 3 4}"
DRY_RUN="${DRY_RUN:-0}"

read -r ds_id plans cfg trainer < <(
  python -c "
import json
d = json.load(open('$REPO_ROOT/configs/experiments.json'))['experiments']['$EXP']
print(d['dataset_id'], d['plans'], d['config'], d['trainer'])
"
)

for fold in $FOLDS; do
  cmd=(nnUNetv2_train "$ds_id" "$cfg" "$fold" -tr "$trainer" -p "$plans" --npz)
  echo "[5-Fold $EXP | Fold $fold] ${cmd[*]}"
  if [[ "$DRY_RUN" != "1" ]]; then
    "${cmd[@]}"
  fi
done
