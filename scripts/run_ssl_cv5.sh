#!/usr/bin/env bash
# Full 80-Case 5-Fold CV Runner (folds 1..4 in parallel on 4xB40) for any nnU-Net 2.9.0
# nnssl Pretrained Foundation Model (e.g. Dataset 507 liver-cropped or 505 full CT).
#
# Features:
#   - Uses isolated `nnunet_ssl_py311` (torch 2.8.0+cu128, nnunetv2 2.9.0, numpy 2.1.3)
#   - 6s stagger per fold + 1 automatic `--c` resume retry against transient ByteNAS I/O blips
#   - Skips any fold that already has `validation/summary.json` (preserves Fold 0!)
#   - Automatically uncrops Dataset 507 predictions back to EXACT full native CT grid
#   - Runs official unmodified evaluation + Nested 5-Fold CV Hysteresis v2 & v3 +
#     LiverGate 10mm + leak-free 80-case 3D CC FP Reranker via `/opt/trials_venv/bin/python`!
#
# Usage:
#   bash scripts/run_ssl_cv5.sh <dataset_id:507|505> <trainer_class> <tag> [model_grep:nnFoundationCNN]
# Example:
#   bash scripts/run_ssl_cv5.sh 507 PretrainedTrainer_TriALS_Blob025_250ep SSL507_CNN_Blob025 nnFoundationCNN
set -euo pipefail

if (( $# < 3 )); then
  echo "Usage: $0 <dataset_id:507|505> <trainer_class> <tag> [model_grep:nnFoundationCNN]" >&2
  exit 2
fi

DS_ID="$1"
TRAINER="$2"
TAG="$3"
MODEL_GREP="${4:-nnFoundationCNN}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
export REPO_ROOT
export TRIALS_BN_ROOT="${TRIALS_BN_ROOT:-/mnt/bn/videocut-dreamina/lrz}"
export TRIALS_WORK_DIR="${TRIALS_WORK_DIR:-/mnt/bn/videocut-dreamina/lrz/ELEC5690-Project/work}"
export nnUNet_raw="$TRIALS_WORK_DIR/nnUNet_raw"
export nnUNet_preprocessed="$TRIALS_WORK_DIR/nnUNet_preprocessed"
export nnUNet_results="$TRIALS_WORK_DIR/nnUNet_results_ssl"
export nnssl_pretrained_models="$TRIALS_BN_ROOT/pretrained_models"
export HF_HOME="$TRIALS_BN_ROOT/.cache/hf"
export MPLCONFIGDIR="/tmp/matplotlib"
export PYTHONPATH="$REPO_ROOT/src:${PYTHONPATH:-}"
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export nnUNet_n_proc_DA=6
export nnUNet_compile=false
mkdir -p "$MPLCONFIGDIR" "$TRIALS_WORK_DIR/logs"

SSL_VENV="$TRIALS_BN_ROOT/venvs/nnunet_ssl_py311"
EVAL_PY="/opt/trials_venv/bin/python"
[[ -x "$EVAL_PY" ]] || EVAL_PY="$SSL_VENV/bin/python"

# shellcheck disable=SC1091
source "$SSL_VENV/bin/activate"

DS_DIR_PRE="$(ls -d "$nnUNet_preprocessed/Dataset${DS_ID}_"* | head -n 1)"
DS_NAME="$(basename "$DS_DIR_PRE")"
PLANS="$(ls -1 "$DS_DIR_PRE"/ptPlans*"$MODEL_GREP"*.json | head -n 1 | xargs basename | sed 's/\.json$//')"
SPLITS="$REPO_ROOT/artifacts/splits_5fold.json"
cp -f "$SPLITS" "$DS_DIR_PRE/splits_final.json"

echo "========== [SSL-CV5 $TAG] DS=$DS_NAME | PLANS=$PLANS | TRAINER=$TRAINER =========="

# Ensure custom PretrainedTrainer_TriALS subclasses are registered in nnunet_ssl_py311
python "$REPO_ROOT/scripts/register_trainers.py"
python - <<'PY'
import nnunetv2
from os.path import join
from pathlib import Path
from nnunetv2.utilities.find_class_by_name import recursive_find_python_class
b = join(nnunetv2.__path__[0], "training", "nnUNetTrainer")
cls = recursive_find_python_class(b, "PretrainedTrainer_TriALS_Blob025_250ep", current_module="nnunetv2.training.nnUNetTrainer")
assert cls is not None, "PretrainedTrainer_TriALS not registered in nnunet_ssl_py311!"
print("[OK] Verified registered:", cls)
PY

RES_CFG="$nnUNet_results/$DS_NAME/${TRAINER}__${PLANS}__3d_fullres"
ts="$(date -u '+%Y%m%d_%H%M%S')"

run_fold_with_retry() {
  local fold="$1" gpu="$2"
  local fdir="$RES_CFG/fold_${fold}"
  if [[ -f "$fdir/validation/summary.json" ]] && (( $(ls -1 "$fdir/validation"/*.npz 2>/dev/null | wc -l || true) >= 16 )); then
    echo "[SSL-CV5 $TAG | fold $fold] Already validated with .npz; skipping."
    return 0
  fi
  export CUDA_VISIBLE_DEVICES="$gpu"
  sleep $(( (fold % 4) * 6 ))
  local extra=()
  [[ -f "$fdir/checkpoint_latest.pth" ]] && extra+=(--c)
  echo "[SSL-CV5 $TAG | fold $fold | GPU $gpu] Launching (${extra[*]:-fresh})..."
  if ! nnUNetv2_train_pretrained "$DS_ID" 3d_fullres "$fold" -p "$PLANS" -tr "$TRAINER" --npz "${extra[@]}"; then
    echo "[SSL-CV5 $TAG | fold $fold | GPU $gpu] Attempt 1 failed; sleeping 20s and retrying --c..."
    sleep 20
    if [[ -f "$fdir/checkpoint_final.pth" ]]; then
      nnUNetv2_train_pretrained "$DS_ID" 3d_fullres "$fold" -p "$PLANS" -tr "$TRAINER" --val --npz
    elif [[ -f "$fdir/checkpoint_latest.pth" ]]; then
      nnUNetv2_train_pretrained "$DS_ID" 3d_fullres "$fold" -p "$PLANS" -tr "$TRAINER" --c --npz
    else
      nnUNetv2_train_pretrained "$DS_ID" 3d_fullres "$fold" -p "$PLANS" -tr "$TRAINER" --npz
    fi
  fi
}

# Launch missing folds (respects optional FOLDS_LIST="1 2 3" and auto-detects visible GPU count!)
NGPU="$(python -c "import torch; print(max(1, torch.cuda.device_count()))")"
TARGET_FOLDS="${FOLDS_LIST:-1 2 3 4 0}"
echo "[SSL-CV5 $TAG] Visible GPUs=$NGPU | Target folds: $TARGET_FOLDS"

PIDS=()
LOGS=()
FOLDS=()
g=0
for fold in $TARGET_FOLDS; do
  fdir="$RES_CFG/fold_${fold}"
  if [[ -f "$fdir/validation/summary.json" ]] && (( $(ls -1 "$fdir/validation"/*.npz 2>/dev/null | wc -l || true) >= 16 )); then
    echo "[SSL-CV5 $TAG] fold_${fold} already DONE."
    continue
  fi
  lf="$TRIALS_WORK_DIR/logs/sslcv5_${TAG}_f${fold}_g${g}_${ts}.log"
  LOGS+=("$lf")
  FOLDS+=("$fold")
  run_fold_with_retry "$fold" "$g" >"$lf" 2>&1 &
  PIDS+=("$!")
  g=$(( (g + 1) % NGPU ))
  if (( ${#PIDS[@]} == NGPU )); then
    while true; do
      alive=0
      for pid in "${PIDS[@]}"; do kill -0 "$pid" 2>/dev/null && alive=$((alive + 1)); done
      echo "--- [HEARTBEAT $(date -u '+%H:%M:%S UTC') | sslcv5:$TAG | alive=$alive/$NGPU] ---"
      nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.total,temperature.gpu --format=csv,noheader 2>/dev/null || true
      for i in "${!PIDS[@]}"; do
        st="DONE"; kill -0 "${PIDS[$i]}" 2>/dev/null && st="RUN "
        ll="$(grep -E "Epoch |Pseudo dice|Yayy|ERROR|Traceback|Exception" "${LOGS[$i]}" 2>/dev/null | tail -n 2 | tr '\n' ' ' | cut -c1-210 || true)"
        echo "  [fold ${FOLDS[$i]} $st] $ll"
      done
      (( alive == 0 )) && break
      sleep 120
    done
    for i in "${!PIDS[@]}"; do
      wait "${PIDS[$i]}" || { echo "!!! fold ${FOLDS[$i]} FAILED:"; tail -n 50 "${LOGS[$i]}"; }
    done
    PIDS=(); LOGS=(); FOLDS=(); g=0
  fi
done

if (( ${#PIDS[@]} > 0 )); then
  while true; do
    alive=0
    for pid in "${PIDS[@]}"; do kill -0 "$pid" 2>/dev/null && alive=$((alive + 1)); done
    echo "--- [HEARTBEAT $(date -u '+%H:%M:%S UTC') | sslcv5:$TAG | alive=$alive/${#PIDS[@]}] ---"
    for i in "${!PIDS[@]}"; do
      st="DONE"; kill -0 "${PIDS[$i]}" 2>/dev/null && st="RUN "
      ll="$(grep -E "Epoch |Pseudo dice|Yayy|ERROR|Traceback" "${LOGS[$i]}" 2>/dev/null | tail -n 2 | tr '\n' ' ' | cut -c1-210 || true)"
      echo "  [fold ${FOLDS[$i]} $st] $ll"
    done
    (( alive == 0 )) && break
    sleep 120
  done
  for i in "${!PIDS[@]}"; do
    wait "${PIDS[$i]}" || { echo "!!! fold ${FOLDS[$i]} FAILED:"; tail -n 50 "${LOGS[$i]}"; }
  done
fi

echo "========== [SSL-CV5 $TAG] Assembling Full 80-Case Native-Grid OOF =========="
GT501="$nnUNet_raw/Dataset501_TriALS_Venous/labelsTr"
CT501="$nnUNet_raw/Dataset501_TriALS_Venous/imagesTr"
LIVER_DIR="$TRIALS_WORK_DIR/liver_masks_fast"
BB_JSON="$nnUNet_raw/$DS_NAME/liver_bboxes.json"
OUT_BASE="$TRIALS_WORK_DIR/eval/$TAG"
OOF_RAW="$OUT_BASE/oof_raw_preds"
OOF_PROB="$OUT_BASE/oof_probs"
mkdir -p "$OOF_RAW" "$OOF_PROB"

for fold in 0 1 2 3 4; do
  vdir="$RES_CFG/fold_${fold}/validation"
  [[ -f "$vdir/summary.json" ]] || { echo "[WARN] Missing fold_${fold} summary.json"; continue; }
  src="$vdir"
  if [[ -f "$BB_JSON" ]]; then
    src="$OUT_BASE/uncropped_fold_${fold}"
    if [[ ! -f "$src/summary.json" ]]; then
      echo "[Uncrop $TAG fold $fold] -> $src"
      "$EVAL_PY" "$REPO_ROOT/scripts/uncrop_predictions.py" \
        --src-dir "$vdir" --bbox-json "$BB_JSON" --native-gt-dir "$GT501" --out-dir "$src"
    fi
  fi
  for f in "$src"/TriALS-*.nii.gz; do ln -sfn "$f" "$OOF_RAW/$(basename "$f")"; done
  for f in "$src"/TriALS-*.npz; do ln -sfn "$f" "$OOF_PROB/$(basename "$f")"; done
done

n_nii="$(ls -1 "$OOF_RAW"/TriALS-*.nii.gz 2>/dev/null | wc -l || true)"
n_npz="$(ls -1 "$OOF_PROB"/TriALS-*.npz 2>/dev/null | wc -l || true)"
echo "[SSL-CV5 $TAG] Pooled $n_nii .nii.gz and $n_npz .npz native-grid OOF cases."
if (( n_nii < 80 )); then
  echo "[INFO] Pooled $n_nii/80 OOF cases so far (partial FOLDS_LIST run); skipping 80-case eval until all 5 folds complete."
  exit 0
fi

"$EVAL_PY" -m trials_g02.eval.official_eval --splits-json "$SPLITS" \
  --pred-dir "$OOF_RAW" --gt-dir "$GT501" --metrics-dir "$OUT_BASE/official_raw"
"$EVAL_PY" -m trials_g02.eval.diagnostics --splits-json "$SPLITS" \
  --pred-dir "$OOF_RAW" --gt-dir "$GT501" --out-dir "$OUT_BASE/diagnostics_raw"

for preset in v2 v3; do
  "$EVAL_PY" -m trials_g02.postprocess.calibrate --splits "$SPLITS" --grid-preset "$preset" \
    --workers 16 --prob-dir "$OOF_PROB" --gt-dir "$GT501" --out-dir "$OUT_BASE/calibrated_${preset}"
  "$EVAL_PY" -m trials_g02.eval.diagnostics --splits-json "$SPLITS" \
    --pred-dir "$OUT_BASE/calibrated_${preset}/nested_oof_predictions" \
    --gt-dir "$GT501" --out-dir "$OUT_BASE/diagnostics_${preset}"
done

if (( $(ls -1 "$LIVER_DIR"/TriALS-*.nii.gz 2>/dev/null | wc -l || true) >= 80 )); then
  "$EVAL_PY" "$REPO_ROOT/scripts/eval_liver_gate.py" --mode gate --splits-json "$SPLITS" \
    --gt-dir "$GT501" --liver-dir "$LIVER_DIR" \
    --pred-dir "$OUT_BASE/calibrated_v3/nested_oof_predictions" \
    --dilate-mm 10.0 --out-dir "$OUT_BASE/gate10_v3"
  "$EVAL_PY" "$REPO_ROOT/scripts/eval_cc_reranker.py" \
    --prob-dir "$OOF_PROB" --ct-dir "$CT501" --liver-dir "$LIVER_DIR" \
    --gt-dir "$GT501" --splits-json "$SPLITS" --tau-grow 0.25 --min-seed 0.45 \
    --ablate --out-dir "$OUT_BASE/cc_reranker_80oof" || true
fi

echo "========== [SSL-CV5 $TAG COMPLETE!] $(date -u '+%Y-%m-%d %H:%M:%S UTC') =========="
