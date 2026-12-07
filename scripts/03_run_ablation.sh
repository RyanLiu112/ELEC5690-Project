#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"

# Equal-budget Fold 0 ablation ladder (250 epochs each).
# Usage:
#   bash scripts/03_run_ablation.sh B0          # Run a single experiment on Fold 0
#   bash scripts/03_run_ablation.sh ALL         # Run B0 -> B1 -> M1 -> M2a -> M2b -> M3 sequentially
#   FOLD=0 DRY_RUN=1 bash scripts/03_run_ablation.sh ALL  # Print exact commands without running
TARGET="${1:-ALL}"
FOLD="${FOLD:-0}"
DRY_RUN="${DRY_RUN:-0}"

run_exp() {
  local exp="$1"
  read -r ds_id ds_name plans cfg trainer < <(
    python -c "
import json
d = json.load(open('$REPO_ROOT/configs/experiments.json'))['experiments']['$exp']
print(d['dataset_id'], d['dataset_name'], d['plans'], d['config'], d['trainer'])
"
  )
  local fold_dir="$nnUNet_results/$ds_name/${trainer}__${plans}__${cfg}/fold_${FOLD}"
  local val_dir="$fold_dir/validation"
  local cmd=(nnUNetv2_train "$ds_id" "$cfg" "$FOLD" -tr "$trainer" -p "$plans" --npz)
  if [[ -f "$fold_dir/checkpoint_latest.pth" && ! -f "$val_dir/summary.json" ]]; then
    cmd+=(--c)
  fi
  echo "=========================================="
  echo "[Ablation $exp | Fold $FOLD] ${cmd[*]}"
  echo "=========================================="
  if [[ "$DRY_RUN" != "1" ]]; then
    if [[ -f "$val_dir/summary.json" && -f "$fold_dir/checkpoint_final.pth" ]]; then
      echo "[Ablation $exp | Fold $FOLD] Already finished ($val_dir/summary.json exists); skipping training."
    elif [[ -f "$fold_dir/checkpoint_final.pth" && ! -f "$val_dir/summary.json" ]]; then
      echo "[Ablation $exp | Fold $FOLD] checkpoint_final.pth exists; running validation only..."
      nnUNetv2_train "$ds_id" "$cfg" "$FOLD" -tr "$trainer" -p "$plans" --val --npz
    else
      "${cmd[@]}"
    fi
    echo "[Ablation $exp | Fold $FOLD] Running official TriALS 6-metric eval..."
    python -m trials_g02.eval.official_eval \
      --splits-json "$REPO_ROOT/artifacts/splits_5fold.json" \
      --fold "$FOLD" \
      --pred-dir "$val_dir" \
      --gt-dir "$nnUNet_raw/$ds_name/labelsTr" \
      --metrics-dir "$TRIALS_WORK_DIR/eval_ablation/${exp}_fold${FOLD}/official"
    python -m trials_g02.eval.diagnostics \
      --splits-json "$REPO_ROOT/artifacts/splits_5fold.json" \
      --fold "$FOLD" \
      --pred-dir "$val_dir" \
      --gt-dir "$nnUNet_raw/$ds_name/labelsTr" \
      --out-dir "$TRIALS_WORK_DIR/eval_ablation/${exp}_fold${FOLD}/diagnostics"
  fi
}

if [[ "$TARGET" == "ALL" ]]; then
  for exp in B0 B1 M1 M2a M2b M3; do
    run_exp "$exp"
  done
else
  run_exp "$TARGET"
fi
