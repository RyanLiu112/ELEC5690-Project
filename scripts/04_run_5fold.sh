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

read -r ds_id ds_name plans cfg trainer < <(
  python -c "
import json
d = json.load(open('$REPO_ROOT/configs/experiments.json'))['experiments']['$EXP']
print(d['dataset_id'], d['dataset_name'], d['plans'], d['config'], d['trainer'])
"
)

for fold in $FOLDS; do
  fold_dir="$nnUNet_results/$ds_name/${trainer}__${plans}__${cfg}/fold_${fold}"
  val_dir="$fold_dir/validation"
  cmd=(nnUNetv2_train "$ds_id" "$cfg" "$fold" -tr "$trainer" -p "$plans" --npz)
  if [[ -f "$fold_dir/checkpoint_latest.pth" && ! -f "$val_dir/summary.json" ]]; then
    cmd+=(--c)
  fi
  echo "[5-Fold $EXP | Fold $fold] ${cmd[*]}"
  if [[ "$DRY_RUN" != "1" ]]; then
    if [[ -f "$val_dir/summary.json" && -f "$fold_dir/checkpoint_final.pth" ]]; then
      echo "[5-Fold $EXP | Fold $fold] Already finished; skipping training."
    elif [[ -f "$fold_dir/checkpoint_final.pth" && ! -f "$val_dir/summary.json" ]]; then
      echo "[5-Fold $EXP | Fold $fold] checkpoint_final.pth exists; running validation only..."
      nnUNetv2_train "$ds_id" "$cfg" "$fold" -tr "$trainer" -p "$plans" --val --npz
    else
      "${cmd[@]}"
    fi
    python -m trials_g02.eval.official_eval \
      --splits-json "$REPO_ROOT/artifacts/splits_5fold.json" \
      --fold "$fold" \
      --pred-dir "$val_dir" \
      --gt-dir "$nnUNet_raw/$ds_name/labelsTr" \
      --metrics-dir "$TRIALS_WORK_DIR/eval_folds/${EXP}_fold${fold}/official" || true
  fi
done
