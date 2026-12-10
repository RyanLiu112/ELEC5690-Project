#!/usr/bin/env bash
# Standalone Multi-GPU 5-Fold Pure From-Scratch Runner (Step C — e.g., 5xB40 for 500ep CV5!).
#
# STRICT COMPLIANCE: 100% from scratch, 100% venous-phase CT only, zero external weights/data.
# Completely independent of Step A and Step B — safe to stop/resume anytime via `--c`!
#
# Usage:
#   EXP_KEY=M5_ResEncL_raw_b025_500ep FOLDS="0 1 2 3 4" bash scripts/run_scratch_cv5_500ep.sh
#   EXP_KEY=M5_ResEncL_b05_500ep      FOLDS="0 1 2 3 4" bash scripts/run_scratch_cv5_500ep.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
export REPO_ROOT
export TRIALS_BN_ROOT="${TRIALS_BN_ROOT:-/mnt/bn/videocut-dreamina/lrz}"
export TRIALS_WORK_DIR="${TRIALS_WORK_DIR:-$TRIALS_BN_ROOT/ELEC5690-Project/work}"
[[ -d /opt/trials_venv/bin ]] && export PATH="/opt/trials_venv/bin:$PATH"
source "$SCRIPT_DIR/env.sh"

EXP_KEY="${EXP_KEY:?Set EXP_KEY from configs/experiments.json}"
FOLDS_STR="${FOLDS:-0 1 2 3 4}"
read -r -a FOLDS_ARR <<< "$FOLDS_STR"

export nnUNet_n_proc_DA=8
export nnUNet_compile=false
export OMP_NUM_THREADS=4
export MPLCONFIGDIR="/tmp/matplotlib"
mkdir -p "$MPLCONFIGDIR"

python "$REPO_ROOT/scripts/register_trainers.py"

read -r ds_id ds_name plans cfg trainer < <(
  python -c "
import json
d = json.load(open('$REPO_ROOT/configs/experiments.json'))['experiments']['$EXP_KEY']
print(d['dataset_id'], d['dataset_name'], d['plans'], d['config'], d['trainer'])
"
)

# Wait if another job is regenerating preprocessed data (prevent FileNotFoundError race)
DATA_ID="$(python -c "import json; print(json.load(open('$nnUNet_preprocessed/$ds_name/${plans}.json'))['configurations']['$cfg']['data_identifier'])" 2>/dev/null || echo 'nnUNetPlans_3d_fullres')"
PP_DIR="$nnUNet_preprocessed/$ds_name/$DATA_ID"
for _w in $(seq 1 60); do
  n_b2nd="$(ls -1 "$PP_DIR"/*.b2nd 2>/dev/null | wc -l || true)"
  if (( n_b2nd >= 160 )); then
    echo "[Prep Check] $PP_DIR ready ($n_b2nd .b2nd files)."
    break
  fi
  echo "[Prep Check] Waiting for $PP_DIR ($n_b2nd/160 .b2nd files)..."
  sleep 15
done

# Ensure frozen 5-fold splits are synced
cp -f "$REPO_ROOT/artifacts/splits_5fold.json" "$nnUNet_preprocessed/$ds_name/splits_final.json"

LOG_DIR="$TRIALS_BN_ROOT/job_logs/scratch_cv5_${EXP_KEY}"
mkdir -p "$LOG_DIR"

echo "========== [PURE FROM-SCRATCH CV5 | $EXP_KEY | ds=$ds_name | tr=$trainer | plans=$plans | cfg=$cfg | folds=${FOLDS_ARR[*]}] =========="
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader || true

PIDS=()
for idx in "${!FOLDS_ARR[@]}"; do
  fold="${FOLDS_ARR[$idx]}"
  fdir="$nnUNet_results/$ds_name/${trainer}__${plans}__${cfg}/fold_${fold}"
  (
    if [[ -f "$fdir/validation/summary.json" ]]; then
      echo "[$EXP_KEY | fold $fold] Already validated; skipping."
      exit 0
    fi
    extra=()
    if [[ -f "$fdir/checkpoint_final.pth" ]]; then
      extra+=(--val)
    elif [[ -f "$fdir/checkpoint_latest.pth" ]]; then
      extra+=(--c)
    fi
    echo "[$EXP_KEY | fold $fold | GPU $idx] nnUNetv2_train $ds_id $cfg $fold -p $plans -tr $trainer --npz ${extra[*]:-}"
    CUDA_VISIBLE_DEVICES="$idx" nnUNetv2_train "$ds_id" "$cfg" "$fold" -p "$plans" -tr "$trainer" --npz "${extra[@]}"
  ) > "$LOG_DIR/fold_${fold}.log" 2>&1 &
  PIDS+=($!)
done

while true; do
  alive=0
  for p in "${PIDS[@]}"; do kill -0 "$p" 2>/dev/null && alive=$((alive + 1)); done
  echo "--- [HEARTBEAT $(date -u '+%H:%M:%S UTC') | $EXP_KEY | alive=$alive/${#PIDS[@]}] ---"
  nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.total,temperature.gpu --format=csv,noheader || true
  for idx in "${!FOLDS_ARR[@]}"; do
    fold="${FOLDS_ARR[$idx]}"
    st="DONE"; kill -0 "${PIDS[$idx]}" 2>/dev/null && st="RUN "
    tail_line="$(grep -E 'Epoch [0-9]+|Pseudo dice|New best|Validation complete|ERROR|Traceback' "$LOG_DIR/fold_${fold}.log" 2>/dev/null | tail -n 2 | tr '\n' ' ' || true)"
    echo "  [fold $fold $st] ${tail_line:0:180}"
  done
  (( alive == 0 )) && break
  sleep 120
done

for idx in "${!PIDS[@]}"; do
  p="${PIDS[$idx]}"
  fold="${FOLDS_ARR[$idx]}"
  if ! wait "$p"; then
    echo "!!! [ERROR | $EXP_KEY | fold $fold FAILED] Last 40 lines of $LOG_DIR/fold_${fold}.log:"
    tail -n 40 "$LOG_DIR/fold_${fold}.log" 2>/dev/null || true
  fi
done

if [[ "${SKIP_FINAL_EVAL:-0}" != "1" ]]; then
  echo "========== [$EXP_KEY GPU TRAINING COMPLETE] Running fast pure from-scratch 80-case update... =========="
  timeout 1200 env RUN_RERANKER=0 EVAL_WORKERS=16 bash "$REPO_ROOT/scripts/eval_80case_from_scratch.sh" || true
fi
echo "========== [PURE FROM-SCRATCH CV5 COMPLETE | $EXP_KEY] $(date -u '+%Y-%m-%d %H:%M:%S UTC') =========="
sleep 60
