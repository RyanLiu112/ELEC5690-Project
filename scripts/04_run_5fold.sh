#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"

# Full 5-fold CV training (saves OOF validation probability .npz for nested-CV calibration).
# Includes slight per-fold stagger and 1 automatic retry to survive transient ByteNAS FUSE hiccups.
# Usage:
#   bash scripts/04_run_5fold.sh M4
#   FOLDS="0 1" bash scripts/04_run_5fold.sh M4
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
  if [[ "$DRY_RUN" != "1" ]]; then
    # Stagger concurrent fold starts by a few seconds so all 4 GPUs never rename checkpoint_final.pth simultaneously
    sleep $(( (fold % 4) * 6 ))

    if [[ -f "$val_dir/summary.json" && -f "$fold_dir/checkpoint_final.pth" ]]; then
      echo "[5-Fold $EXP | Fold $fold] Already finished; skipping training."
    elif [[ -f "$fold_dir/checkpoint_final.pth" && ! -f "$val_dir/summary.json" ]]; then
      echo "[5-Fold $EXP | Fold $fold] checkpoint_final.pth exists; running validation only..."
      nnUNetv2_train "$ds_id" "$cfg" "$fold" -tr "$trainer" -p "$plans" --val --npz
    else
      ok=0
      for attempt in 1 2; do
        cmd=(nnUNetv2_train "$ds_id" "$cfg" "$fold" -tr "$trainer" -p "$plans" --npz)
        if [[ -f "$fold_dir/checkpoint_latest.pth" && ! -f "$val_dir/summary.json" ]]; then
          cmd+=(--c)
        fi
        echo "[5-Fold $EXP | Fold $fold | attempt $attempt] ${cmd[*]}"
        if "${cmd[@]}"; then
          ok=1
          break
        fi
        echo "[5-Fold $EXP | Fold $fold | attempt $attempt] exited non-zero; checking checkpoints before retry..."
        sleep 15
        if [[ -f "$fold_dir/checkpoint_final.pth" && ! -f "$val_dir/summary.json" ]]; then
          if nnUNetv2_train "$ds_id" "$cfg" "$fold" -tr "$trainer" -p "$plans" --val --npz; then
            ok=1
            break
          fi
        fi
      done
      if (( ok == 0 )); then
        echo "[5-Fold $EXP | Fold $fold] FAILED after 2 attempts!" >&2
        exit 1
      fi
    fi

    if [[ ! -f "$TRIALS_WORK_DIR/eval_folds/${EXP}_fold${fold}/official/metrics.csv" ]]; then
      python -m trials_g02.eval.official_eval \
        --splits-json "$REPO_ROOT/artifacts/splits_5fold.json" \
        --fold "$fold" \
        --pred-dir "$val_dir" \
        --gt-dir "$nnUNet_raw/$ds_name/labelsTr" \
        --metrics-dir "$TRIALS_WORK_DIR/eval_folds/${EXP}_fold${fold}/official" || true
    fi
  else
    echo "[DRY-RUN 5-Fold $EXP | Fold $fold] nnUNetv2_train $ds_id $cfg $fold -tr $trainer -p $plans --npz"
  fi
done
