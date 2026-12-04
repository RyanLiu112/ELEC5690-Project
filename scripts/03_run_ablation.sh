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
  read -r ds_id plans cfg trainer < <(
    python -c "
import json
d = json.load(open('$REPO_ROOT/configs/experiments.json'))['experiments']['$exp']
print(d['dataset_id'], d['plans'], d['config'], d['trainer'])
"
  )
  local cmd=(nnUNetv2_train "$ds_id" "$cfg" "$FOLD" -tr "$trainer" -p "$plans" --npz)
  echo "=========================================="
  echo "[Ablation $exp | Fold $FOLD] ${cmd[*]}"
  echo "=========================================="
  if [[ "$DRY_RUN" != "1" ]]; then
    "${cmd[@]}"
  fi
}

if [[ "$TARGET" == "ALL" ]]; then
  for exp in B0 B1 M1 M2a M2b M3; do
    run_exp "$exp"
  done
else
  run_exp "$TARGET"
fi
