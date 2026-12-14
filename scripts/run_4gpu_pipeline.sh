#!/usr/bin/env bash
set -euo pipefail
# 4x-H20 parallel strict OOF probability exporter for teammate checkpoints 01-03 + Training-Free TTA variants.
WORK="/m2v_intern_v3/yeyuxiao/verl-omni-1130h3/codex/1212在润泽ckpt基础上继续构建"
REPO="$WORK/ELEC5690-Project"
CKPT_DIR="$WORK/checkpoints"
WEIGHTS_ROOT="/tmp/trials_g02_weights"
DATA_ROOT="/m2v_intern_v3/yeyuxiao/verl-omni-1130h3/codex/1210悉尼做xiaomeng项目/data/TriALS-Seg/Dataset_TriALS"
OOF_ROOT="$WORK/oof_probs_teammate"
LOGDIR="$WORK/logs_infer"
PY="/tmp/trials_g02_venv/bin/python"
INFER="$REPO/scripts/infer_teammate_oof_4gpu.py"

mkdir -p "$WEIGHTS_ROOT" "$OOF_ROOT" "$LOGDIR"
export nnUNet_raw=/tmp/nnunet_raw
export nnUNet_preprocessed=/tmp/nnunet_preprocessed
export nnUNet_results="$WEIGHTS_ROOT"
export nnUNet_compile=false
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=1

run_4gpu_export() {
  local model_key="$1"
  local tag="$2"
  local tile_step="$3"
  local delta_hu="$4"
  local out_dir="$OOF_ROOT/${model_key}_${tag}"
  mkdir -p "$out_dir"
  if [ "$(ls "$out_dir"/*.npz 2>/dev/null | wc -l)" -ge 80 ]; then
    echo "[SKIP] ${model_key}_${tag} already has 80/80 OOF .npz files."
    return 0
  fi
  echo "=== [4x H20] Exporting ${model_key}_${tag} (step=${tile_step}, dHU=${delta_hu}) ==="
  local pids=()
  for g in 0 1 2 3; do
    CUDA_VISIBLE_DEVICES=$g "$PY" -u "$INFER" \
      --model-key "$model_key" \
      --weights-root "$WEIGHTS_ROOT" \
      --data-root "$DATA_ROOT" \
      --out-dir "$out_dir" \
      --tile-step "$tile_step" \
      --delta-hu "$delta_hu" \
      --worker-id "$g" --num-workers 4 \
      > "$LOGDIR/${model_key}_${tag}_gpu${g}.log" 2>&1 &
    pids+=($!)
  done
  local fail=0
  for p in "${pids[@]}"; do if ! wait "$p"; then fail=1; fi; done
  if [ "$fail" -ne 0 ]; then
    echo "[ERROR] ${model_key}_${tag} had a worker failure!" >&2
    exit 1
  fi
  echo "[OK] ${model_key}_${tag} -> $(ls "$out_dir"/*.npz | wc -l)/80 files complete."
}

unpack_if_ready() {
  local archive="$1"
  local marker="$WEIGHTS_ROOT/.unpacked_${archive}"
  if [ -f "$marker" ]; then return 0; fi
  echo "Waiting for verified archive $archive (no .aria2 sidecar)..."
  while [ ! -f "$CKPT_DIR/$archive" ] || [ -f "$CKPT_DIR/${archive}.aria2" ]; do
    sleep 15
  done
  echo "Verifying SHA256 for $archive..."
  (cd "$CKPT_DIR" && grep "$archive" SHA256SUMS.txt | sha256sum -c -)
  echo "Unpacking $archive into $WEIGHTS_ROOT (fast NVMe)..."
  tar -xzf "$CKPT_DIR/$archive" -C "$WEIGHTS_ROOT"
  touch "$marker"
}

# Stage 1: Standard 8-Flip OOF (reproduces teammate's exact 01, 02, 03 probabilities!)
unpack_if_ready "01_M5L_mw_500ep_5fold.tar.gz"
run_4gpu_export "01_M5L_mw_500" "std" 0.5 0.0

unpack_if_ready "03_M3_mw_250ep_5fold.tar.gz"
run_4gpu_export "03_M3_mw_250" "std" 0.5 0.0

unpack_if_ready "02_M5L_raw_500ep_5fold.tar.gz"
run_4gpu_export "02_M5L_raw_500" "std" 0.5 0.0

# Stage 2: Training-Free Physics-Aware Contrast/HU-Shift TTA (+/- 12 HU on the two 500ep ResEnc-L models!)
run_4gpu_export "01_M5L_mw_500" "hu_m12" 0.5 -12.0
run_4gpu_export "01_M5L_mw_500" "hu_p12" 0.5  12.0
run_4gpu_export "02_M5L_raw_500" "hu_m12" 0.5 -12.0
run_4gpu_export "02_M5L_raw_500" "hu_p12" 0.5  12.0

# Stage 3: Training-Free Dense-Overlap Sliding-Window TTA (tile_step_size=0.35 on the two 500ep ResEnc-L models!)
run_4gpu_export "01_M5L_mw_500" "step35" 0.35 0.0
run_4gpu_export "02_M5L_raw_500" "step35" 0.35 0.0

echo "=== ALL TEAMMATE OOF & TRAINING-FREE TTA EXPORTS 100% COMPLETE ==="
