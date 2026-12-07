#!/usr/bin/env bash
# Shared Merlin worker bootstrap (idempotent, multi-job safe via flock).
# Handles both torch==2.8.x base images and devbox.pytorch2:v28 (py311 + cu129 + torch 2.9.1).
# Note: nnunetv2==2.8.1 declares `torch>=2.1.2,!=2.9.*` due to an upstream torch 2.9 3D-conv bug,
# so on torch 2.9 base images we prefer an isolated venv with torch==2.8.0 (cu129/cu128) on ByteNAS,
# falling back cleanly to system torch 2.9.1 if torch 2.8 wheel is unreachable.
# Usage: source scripts/merlin_bootstrap.sh
set -euo pipefail

export TRIALS_BN_ROOT="${TRIALS_BN_ROOT:-/mnt/bn/videocut-dreamina/lrz}"
export TRIALS_VENV="${TRIALS_VENV:-$TRIALS_BN_ROOT/venvs/trials_py311}"
export PIP_CACHE_DIR="${PIP_CACHE_DIR:-$TRIALS_BN_ROOT/.cache/pip}"
export TORCH_HOME="${TORCH_HOME:-$TRIALS_BN_ROOT/.cache/torch}"
export HF_HOME="${HF_HOME:-$TRIALS_BN_ROOT/.cache/hf}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib}"
export nnUNet_n_proc_DA="${nnUNet_n_proc_DA:-12}"

mkdir -p "$TRIALS_BN_ROOT/venvs" "$PIP_CACHE_DIR" "$TORCH_HOME" "$HF_HOME" "$MPLCONFIGDIR"

echo "========== [MERLIN BOOTSTRAP] $(date -u '+%Y-%m-%d %H:%M:%S UTC') =========="
echo "Host: $(hostname) | User: $(whoami) | CPUs: $(nproc)"
free -h || true
nvidia-smi || true
df -h "$TRIALS_BN_ROOT" || true

PY_SYS="$(command -v python3 || command -v python)"
if ! "$PY_SYS" -c "import torch" 2>/dev/null; then
  for cand in /opt/conda/bin/python3 /usr/local/bin/python3 /usr/bin/python3; do
    if [[ -x "$cand" ]] && "$cand" -c "import torch" 2>/dev/null; then
      PY_SYS="$cand"
      break
    fi
  done
fi
echo "System Python: $PY_SYS ($($PY_SYS --version 2>&1))"

SYS_TORCH="$("$PY_SYS" -c "
import torch
print(torch.__version__)
" 2>/dev/null || echo "none")"
echo "System torch: $SYS_TORCH"

"$PY_SYS" -c "
import torch
print('System torch detail:', torch.__version__, '| cuda:', torch.version.cuda, '| avail:', torch.cuda.is_available(), '| gpus:', torch.cuda.device_count())
if torch.cuda.is_available():
    print('GPU 0:', torch.cuda.get_device_name(0), '| cap:', torch.cuda.get_device_capability(0))
" || true

LOCK_FILE="$TRIALS_BN_ROOT/venvs/.trials_py311.lock"
READY_MARKER="$TRIALS_VENV/.deps_ready_v2_nnunet281_scipy1141"

verify_stack() {
  python -c "
import torch, torch.nn as nn, numpy, scipy, nibabel, SimpleITK, medpy, nnunetv2
import scipy.ndimage.measurements
from importlib.metadata import version
print('Verified stack:',
      'torch=', torch.__version__,
      'cuda=', torch.version.cuda,
      'numpy=', numpy.__version__,
      'scipy=', scipy.__version__,
      'nnunetv2=', version('nnunetv2'),
      'medpy=', version('medpy'),
      'SimpleITK=', SimpleITK.__version__, flush=True)
assert tuple(map(int, scipy.__version__.split('.')[:2])) < (1, 15), 'scipy>=1.15 breaks official evaluate.py!'
if torch.cuda.is_available():
    m = nn.Conv3d(3, 8, 3, padding=1).cuda()
    x = torch.randn(1, 3, 16, 16, 16, device='cuda')
    with torch.amp.autocast('cuda', dtype=torch.bfloat16):
        y = m(x).sum()
    y.backward()
    print('CUDA Conv3d bf16 fwd+bwd OK on', torch.cuda.get_device_name(0), 'cap=', torch.cuda.get_device_capability(0), flush=True)
"
}

setup_venv() {
  if [[ -x "$TRIALS_VENV/bin/python" && -f "$READY_MARKER" ]]; then
    # shellcheck disable=SC1091
    source "$TRIALS_VENV/bin/activate"
    if verify_stack 2>/dev/null; then
      echo "[Bootstrap] Reusing verified persistent venv at $TRIALS_VENV"
      return 0
    fi
    echo "[Bootstrap] Existing venv failed verification; rebuilding..."
    deactivate || true
    rm -f "$READY_MARKER"
  fi

  local pip_idx=""
  if curl -sSf --max-time 4 https://bytedpypi.byted.org/simple/ >/dev/null 2>&1; then
    pip_idx="-i https://bytedpypi.byted.org/simple/ --extra-index-url https://pypi.org/simple"
    echo "[Bootstrap] Using ByteDPyPI (byted.org) + PyPI fallback."
  elif curl -sSf --max-time 4 https://bytedpypi.tiktok-row.org/simple/ >/dev/null 2>&1; then
    pip_idx="-i https://bytedpypi.tiktok-row.org/simple/ --extra-index-url https://pypi.org/simple"
    echo "[Bootstrap] Using ByteDPyPI (tiktok-row.org) + PyPI fallback."
  else
    echo "[Bootstrap] Internal ByteDPyPI unreachable; using default PyPI."
  fi

  local pkgs=(
    "scipy==1.14.1"
    "nibabel>=5.0"
    "SimpleITK>=2.2.1"
    "scikit-learn>=1.3"
    "matplotlib>=3.7"
    "tqdm>=4.65"
    "medpy>=0.5.2"
    "nnunetv2==2.8.1"
    "pytest>=7.4"
  )

  create_venv() {
    local dst="$1"
    shift
    if "$PY_SYS" -m venv "$@" "$dst"; then
      return 0
    fi
    echo "[Bootstrap] python3 -m venv failed (missing ensurepip?); trying virtualenv..."
    rm -rf "$dst"
    "$PY_SYS" -m pip install --no-cache-dir --default-timeout=30 -i https://bytedpypi.byted.org/simple/ virtualenv \
      || "$PY_SYS" -m pip install --no-cache-dir --default-timeout=30 virtualenv
    "$PY_SYS" -m virtualenv "$@" "$dst"
  }

  # Prefer clean isolated venv with torch==2.8.0 (CUDA 12.9/12.8) when system torch is 2.9.* or missing
  if [[ "$SYS_TORCH" == 2.9.* || "$SYS_TORCH" == "none" ]]; then
    echo "[Bootstrap] System torch is $SYS_TORCH; trying isolated venv with torch==2.8.0+cu129/cu128..."
    rm -rf "$TRIALS_VENV"
    if create_venv "$TRIALS_VENV"; then
      # shellcheck disable=SC1091
      source "$TRIALS_VENV/bin/activate"
      pip install --default-timeout=30 --retries=2 --upgrade pip wheel setuptools || true

      local torch_ok=0
      if [[ -n "$pip_idx" ]] && pip install --default-timeout=60 --retries=2 -i https://bytedpypi.byted.org/simple/ torch==2.8.0 torchvision==0.23.0; then
        torch_ok=1
      elif pip install --default-timeout=60 --retries=2 --index-url https://download.pytorch.org/whl/cu129 torch==2.8.0 torchvision==0.23.0; then
        torch_ok=1
      elif pip install --default-timeout=60 --retries=2 --index-url https://download.pytorch.org/whl/cu128 torch==2.8.0 torchvision==0.23.0; then
        torch_ok=1
      fi

      if [[ "$torch_ok" == "1" ]]; then
        local constraint="/tmp/torch_constraint_$$.txt"
        python -c "import torch; print(f'torch=={torch.__version__.split(\"+\")[0]}')" > "$constraint"
        # shellcheck disable=SC2086
        if pip install --default-timeout=60 --retries=2 $pip_idx -c "$constraint" "numpy>=1.26,<2.0" "${pkgs[@]}" \
          || pip install --default-timeout=60 --retries=2 $pip_idx -c "$constraint" "numpy>=1.26,<2.3" "${pkgs[@]}"; then
          rm -f "$constraint"
          if verify_stack; then
            touch "$READY_MARKER"
            return 0
          fi
        else
          rm -f "$constraint"
        fi
        echo "[Bootstrap] WARN: torch 2.8.0 venv failed install/CUDA check; falling back to system torch ($SYS_TORCH)..."
      else
        echo "[Bootstrap] WARN: Could not install torch==2.8.0; falling back to system torch ($SYS_TORCH)..."
      fi
      deactivate || true
      rm -rf "$TRIALS_VENV"
    fi
  fi

  # Fallback / native path: --system-site-packages preserving system CUDA torch
  echo "[Bootstrap] Creating --system-site-packages venv at $TRIALS_VENV ..."
  create_venv "$TRIALS_VENV" --system-site-packages
  # shellcheck disable=SC1091
  source "$TRIALS_VENV/bin/activate"

  if [[ "$SYS_TORCH" == 2.9.* ]]; then
    # Install nnunetv2 dependencies explicitly, then nnunetv2==2.8.1 --no-deps to keep system torch 2.9.1+cu129
    local subdeps=(
      "scipy==1.14.1"
      "nibabel>=5.0"
      "SimpleITK>=2.2.1"
      "scikit-learn>=1.3"
      "scikit-image>=0.19.3"
      "matplotlib>=3.7"
      "seaborn"
      "pandas"
      "tqdm>=4.65"
      "medpy>=0.5.2"
      "acvl-utils>=0.2.6,<0.3"
      "dynamic-network-architectures>=0.4.4,<0.5"
      "batchgenerators>=0.25.1"
      "batchgeneratorsv2>=0.3.2"
      "blosc2>=3.3.2"
      "connected-components-3d"
      "dicom2nifti"
      "graphviz"
      "imagecodecs"
      "imageio"
      "tifffile"
      "yacs"
      "einops"
      "pytest>=7.4"
      "requests"
      "psutil"
    )
    # shellcheck disable=SC2086
    pip install $pip_idx --upgrade-strategy only-if-needed "numpy>=1.26,<2.3" "${subdeps[@]}"
    # shellcheck disable=SC2086
    pip install $pip_idx --no-deps "nnunetv2==2.8.1"
  else
    local constraint="/tmp/torch_constraint_$$.txt"
    python -c "import torch; print(f'torch=={torch.__version__.split(\"+\")[0]}')" > "$constraint"
    # shellcheck disable=SC2086
    pip install $pip_idx -c "$constraint" "numpy>=1.26,<2.0" "${pkgs[@]}" \
      || pip install $pip_idx -c "$constraint" "numpy>=1.26,<2.3" "${pkgs[@]}"
    rm -f "$constraint"
  fi

  verify_stack
  touch "$READY_MARKER"
}

LOCK_FILE="/tmp/.trials_py311.lock"
if command -v flock >/dev/null 2>&1; then
  (
    flock -w 1800 9
    setup_venv
  ) 9>"$LOCK_FILE"
else
  setup_venv
fi

# shellcheck disable=SC1091
source "$TRIALS_VENV/bin/activate"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "$SCRIPT_DIR/env.sh"

python "$REPO_ROOT/scripts/register_trainers.py"

echo "[Bootstrap] Active python: $(which python) | REPO_ROOT=$REPO_ROOT | TRIALS_DATA_DIR=$TRIALS_DATA_DIR | TRIALS_WORK_DIR=$TRIALS_WORK_DIR"
