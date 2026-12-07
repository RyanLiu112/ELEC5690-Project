#!/usr/bin/env bash
# Shared Merlin worker bootstrap (idempotent, multi-job safe via flock).
# Usage: source scripts/merlin_bootstrap.sh
set -euo pipefail

export TRIALS_BN_ROOT="${TRIALS_BN_ROOT:-/mnt/bn/videocut-dreamina/lrz}"
export TRIALS_VENV="${TRIALS_VENV:-$TRIALS_BN_ROOT/venvs/trials_py311}"
export PIP_CACHE_DIR="${PIP_CACHE_DIR:-$TRIALS_BN_ROOT/.cache/pip}"
export TORCH_HOME="${TORCH_HOME:-$TRIALS_BN_ROOT/.cache/torch}"
export HF_HOME="${HF_HOME:-$TRIALS_BN_ROOT/.cache/hf}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib}"
export nnUNet_n_proc_DA="${nnUNet_n_proc_DA:-12}"
export TORCHDYNAMO_DISABLE="${TORCHDYNAMO_DISABLE:-0}"

mkdir -p "$TRIALS_BN_ROOT/venvs" "$PIP_CACHE_DIR" "$TORCH_HOME" "$HF_HOME" "$MPLCONFIGDIR"

echo "========== [MERLIN BOOTSTRAP] $(date -u '+%Y-%m-%d %H:%M:%S UTC') =========="
echo "Host: $(hostname) | User: $(whoami) | CPUs: $(nproc)"
free -h || true
nvidia-smi || true
df -h "$TRIALS_BN_ROOT" || true

PY_SYS="$(command -v python3 || command -v python)"
echo "System Python: $PY_SYS ($($PY_SYS --version 2>&1))"

# Verify system PyTorch + CUDA sanity before touching venv
"$PY_SYS" -c "
import torch
print('System torch:', torch.__version__, '| cuda:', torch.version.cuda, '| avail:', torch.cuda.is_available(), '| gpus:', torch.cuda.device_count())
if torch.cuda.is_available():
    print('GPU 0:', torch.cuda.get_device_name(0), '| cap:', torch.cuda.get_device_capability(0))
    x = torch.randn(32, 32, device='cuda')
    y = (x @ x.T).sum().item()
    print('CUDA matmul smoke test OK:', round(y, 3))
"

LOCK_FILE="$TRIALS_BN_ROOT/venvs/.trials_py311.lock"
READY_MARKER="$TRIALS_VENV/.deps_ready_nnunet281_scipy1141"

setup_venv() {
  if [[ ! -x "$TRIALS_VENV/bin/python" ]]; then
    echo "[Bootstrap] Creating venv (with --system-site-packages) at $TRIALS_VENV ..."
    "$PY_SYS" -m venv --system-site-packages "$TRIALS_VENV" || {
      echo "[Bootstrap] python3 -m venv failed; installing virtualenv..."
      "$PY_SYS" -m pip install --no-cache-dir -i https://bytedpypi.byted.org/simple/ virtualenv \
        || "$PY_SYS" -m pip install --no-cache-dir virtualenv
      "$PY_SYS" -m virtualenv --system-site-packages "$TRIALS_VENV"
    }
  fi

  # shellcheck disable=SC1091
  source "$TRIALS_VENV/bin/activate"

  if [[ -f "$READY_MARKER" ]]; then
    if python -c "import torch, nnunetv2, medpy, SimpleITK, nibabel, scipy, scipy.ndimage.measurements, sklearn, matplotlib, tqdm; assert tuple(map(int, scipy.__version__.split('.')[:2])) < (1, 15)" 2>/dev/null; then
      echo "[Bootstrap] Reusing verified persistent venv at $TRIALS_VENV"
      return 0
    fi
    echo "[Bootstrap] Marker existed but import check failed; reinstalling deps..."
    rm -f "$READY_MARKER"
  fi

  local pip_idx=""
  if curl -sSf --max-time 5 https://bytedpypi.byted.org/simple/ >/dev/null 2>&1; then
    pip_idx="-i https://bytedpypi.byted.org/simple/ --extra-index-url https://pypi.org/simple"
    echo "[Bootstrap] Using ByteDPyPI mirror + PyPI fallback."
  else
    echo "[Bootstrap] ByteDPyPI unreachable; using default PyPI."
  fi

  # Pin current system torch version via constraint so pip NEVER downgrades/overwrites CUDA torch!
  local constraint="/tmp/torch_constraint_$$.txt"
  python -c "
import torch
print(f'torch=={torch.__version__.split(\"+\")[0]}')
" > "$constraint"

  # Try numpy<2 first (maximum compatibility with scipy 1.14.1 + medpy 0.5.2); fall back to numpy<2.3 if needed.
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

  # shellcheck disable=SC2086
  pip install $pip_idx -c "$constraint" "numpy>=1.26,<2.0" "${pkgs[@]}" \
    || pip install $pip_idx -c "$constraint" "numpy>=1.26,<2.3" "${pkgs[@]}" \
    || {
      echo "[Bootstrap] Retry without torch constraint (protecting existing torch via --upgrade-strategy only-if-needed)..."
      pip install $pip_idx --upgrade-strategy only-if-needed "numpy>=1.26,<2.3" "${pkgs[@]}"
    }
  rm -f "$constraint"

  python -c "
import torch, numpy, scipy, nibabel, SimpleITK, medpy, nnunetv2
import scipy.ndimage.measurements
from importlib.metadata import version
print('Verified stack:',
      'torch=', torch.__version__,
      'cuda=', torch.version.cuda,
      'numpy=', numpy.__version__,
      'scipy=', scipy.__version__,
      'nnunetv2=', version('nnunetv2'),
      'medpy=', version('medpy'),
      'SimpleITK=', SimpleITK.__version__)
assert tuple(map(int, scipy.__version__.split('.')[:2])) < (1, 15), 'scipy>=1.15 breaks official evaluate.py!'
"
  touch "$READY_MARKER"
}

if command -v flock >/dev/null 2>&1; then
  (
    flock -w 1800 9
    setup_venv
  ) 9>"$LOCK_FILE"
else
  setup_venv
fi

# Activate inside caller shell
# shellcheck disable=SC1091
source "$TRIALS_VENV/bin/activate"

# Load repo env & register custom TriALS trainers inside nnunetv2 (idempotent & safe)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "$SCRIPT_DIR/env.sh"

# Ensure custom trainers are discoverable inside nnunetv2 regardless of nnUNet_extTrainer behavior
if command -v flock >/dev/null 2>&1; then
  (flock -w 120 8; python "$REPO_ROOT/scripts/register_trainers.py") 8>"$TRIALS_BN_ROOT/venvs/.register.lock"
else
  python "$REPO_ROOT/scripts/register_trainers.py"
fi

echo "[Bootstrap] Active python: $(which python) | REPO_ROOT=$REPO_ROOT | TRIALS_DATA_DIR=$TRIALS_DATA_DIR | TRIALS_WORK_DIR=$TRIALS_WORK_DIR"
