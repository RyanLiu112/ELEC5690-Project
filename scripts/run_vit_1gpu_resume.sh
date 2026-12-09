#!/usr/bin/env bash
# Right-sized 1xB40 Resume Runner for 674M MIC-DKFZ/nnFoundationViT (Primus, Dataset507).
# Resumes from `checkpoint_latest.pth` via `--c` (zero wasted GPUs after CNNs finish in Job #8!)
# and immediately uncrops + officially evaluates Dataset507 ViT + updates SUPERENS_SUMMARY.md!
set -euo pipefail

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
export nnUNet_n_proc_DA=8
export nnUNet_compile=false
mkdir -p "$MPLCONFIGDIR"

SSL_VENV="$TRIALS_BN_ROOT/venvs/nnunet_ssl_py311"
EVAL_PY="/opt/trials_venv/bin/python"
[[ -x "$EVAL_PY" ]] || EVAL_PY="$SSL_VENV/bin/python"

# shellcheck disable=SC1091
source "$SSL_VENV/bin/activate"

VIT_507_PLANS="$(ls -1 "$nnUNet_preprocessed/Dataset507_TriALS_LiverRaw_SSL"/ptPlans*nnFoundationViT*.json | head -n 1 | xargs basename | sed 's/\.json$//')"
TR_VIT="PretrainedTrainer_Primusx_150ep"
FDIR="$nnUNet_results/Dataset507_TriALS_LiverRaw_SSL/${TR_VIT}__${VIT_507_PLANS}__3d_fullres/fold_0"

echo "========== [1xB40 ViT RESUME] Dataset507 | PLANS=$VIT_507_PLANS | TRAINER=$TR_VIT =========="
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader || true

if [[ ! -f "$FDIR/validation/summary.json" ]]; then
  extra=()
  if [[ -f "$FDIR/checkpoint_final.pth" ]]; then
    extra+=(--val)
  elif [[ -f "$FDIR/checkpoint_latest.pth" ]]; then
    extra+=(--c)
  fi
  echo "[ViT 1xB40] Launching nnUNetv2_train_pretrained 507 3d_fullres 0 -p $VIT_507_PLANS -tr $TR_VIT --npz ${extra[*]:-}"
  if ! nnUNetv2_train_pretrained 507 3d_fullres 0 -p "$VIT_507_PLANS" -tr "$TR_VIT" --npz "${extra[@]}"; then
    echo "[ViT 1xB40] Attempt 1 failed; sleeping 20s and retrying..."
    sleep 20
    if [[ -f "$FDIR/checkpoint_final.pth" ]]; then
      nnUNetv2_train_pretrained 507 3d_fullres 0 -p "$VIT_507_PLANS" -tr "$TR_VIT" --val --npz
    else
      nnUNetv2_train_pretrained 507 3d_fullres 0 -p "$VIT_507_PLANS" -tr "$TR_VIT" --c --npz
    fi
  fi
else
  echo "[ViT 1xB40] Already validated ($FDIR/validation/summary.json)!"
fi

echo "========== [1xB40 ViT EVAL] Uncropping & Running 3-Family Super-Ensemble =========="
EVAL_WORKERS=12 bash "$REPO_ROOT/scripts/eval_ssl_and_superens.sh" || true
echo "========== [1xB40 ViT COMPLETE] $(date -u '+%Y-%m-%d %H:%M:%S UTC') =========="
