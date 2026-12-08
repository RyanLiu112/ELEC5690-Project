#!/usr/bin/env bash
# Shared Merlin worker bootstrap (idempotent, multi-process safe).
# Checks whether system PyTorch actually supports the node's GPU compute capability
# (e.g. RTX PRO 6000 Blackwell = sm_120 / CC 12.0!). If system torch is 2.9.* or lacks
# sm_120 kernels (as in byted-torch 2.12.0 on devbox.pytorch2:v28), creates a clean
# isolated virtualenv on ByteNAS with upstream CUDA PyTorch supporting sm_120 +
# nnunetv2==2.8.1 + scipy==1.14.1 (<1.15 required by official evaluate.py) + medpy.
# Usage: source scripts/merlin_bootstrap.sh
set -euo pipefail

export TRIALS_BN_ROOT="${TRIALS_BN_ROOT:-/mnt/bn/videocut-dreamina/lrz}"
if [[ -z "${TRIALS_VENV:-}" && -x "/opt/trials_venv/bin/python" ]]; then
  export TRIALS_VENV="/opt/trials_venv"
else
  export TRIALS_VENV="${TRIALS_VENV:-$TRIALS_BN_ROOT/venvs/trials_py311_sm120}"
fi
export PIP_CACHE_DIR="${PIP_CACHE_DIR:-$TRIALS_BN_ROOT/.cache/pip}"
export TORCH_HOME="${TORCH_HOME:-$TRIALS_BN_ROOT/.cache/torch}"
export HF_HOME="${HF_HOME:-$TRIALS_BN_ROOT/.cache/hf}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib}"
export nnUNet_n_proc_DA="${nnUNet_n_proc_DA:-6}"

mkdir -p "$TRIALS_BN_ROOT/venvs" "$PIP_CACHE_DIR" "$TORCH_HOME" "$HF_HOME" "$MPLCONFIGDIR"

echo "========== [MERLIN BOOTSTRAP] $(date -u '+%Y-%m-%d %H:%M:%S UTC') =========="
echo "Host: $(hostname) | User: $(whoami) | CPUs(nproc): $(nproc)"
free -h || true
nvidia-smi || true
df -h "$TRIALS_BN_ROOT" || true

PY_SYS="$(command -v python3 || command -v python)"
echo "System Python: $PY_SYS ($($PY_SYS --version 2>&1))"

check_torch_cuda() {
  local pybin="$1"
  "$pybin" -c "
import torch, torch.nn as nn
print('  torch:', torch.__version__, '| cuda:', torch.version.cuda, '| gpus:', torch.cuda.device_count(), '| archs:', torch.cuda.get_arch_list(), flush=True)
assert torch.cuda.is_available(), 'CUDA not available'
major, minor = torch.cuda.get_device_capability(0)
print(f'  GPU 0: {torch.cuda.get_device_name(0)} (CC {major}.{minor})', flush=True)
# Test actual fp32 + fp16 + bf16 Conv3d fwd+bwd on GPU (catches missing sm_120 kernels!)
m = nn.Conv3d(3, 8, 3, padding=1).cuda()
x = torch.randn(1, 3, 16, 16, 16, device='cuda')
y = m(x).sum()
y.backward()
with torch.amp.autocast('cuda', dtype=torch.float16):
    y2 = m(x).sum()
y2.backward()
with torch.amp.autocast('cuda', dtype=torch.bfloat16):
    y3 = m(x).sum()
y3.backward()
torch.cuda.synchronize()
print('  [OK] Conv3d fp32/fp16/bf16 fwd+bwd passed!', flush=True)
"
}

verify_full_stack() {
  local pybin="$1"
  check_torch_cuda "$pybin"
  "$pybin" -c "
import numpy, scipy, nibabel, SimpleITK, medpy, nnunetv2
import scipy.ndimage.measurements
from importlib.metadata import version
print('  [OK] Stack:',
      'numpy=', numpy.__version__,
      'scipy=', scipy.__version__,
      'nnunetv2=', version('nnunetv2'),
      'medpy=', version('medpy'),
      'SimpleITK=', SimpleITK.__version__, flush=True)
assert tuple(map(int, scipy.__version__.split('.')[:2])) < (1, 15), 'scipy>=1.15 breaks official evaluate.py!'
"
}

READY_MARKER="$TRIALS_VENV/.deps_ready_v3_sm120_nnunet281_scipy1141"

setup_venv() {
  if [[ "$TRIALS_VENV" == "/opt/trials_venv" && -x "/opt/trials_venv/bin/python" ]]; then
    echo "[Bootstrap] Checking image-baked venv at /opt/trials_venv ..."
    if verify_full_stack "/opt/trials_venv/bin/python"; then
      echo "[Bootstrap] Reusing image-baked venv at /opt/trials_venv (zero runtime install!)"
      return 0
    fi
    echo "[Bootstrap] /opt/trials_venv check failed; falling back to ByteNAS venv..."
    export TRIALS_VENV="$TRIALS_BN_ROOT/venvs/trials_py311_sm120"
    READY_MARKER="$TRIALS_VENV/.deps_ready_v3_sm120_nnunet281_scipy1141"
  fi
  if [[ -x "$TRIALS_VENV/bin/python" && -f "$READY_MARKER" ]]; then
    echo "[Bootstrap] Checking cached venv at $TRIALS_VENV ..."
    if verify_full_stack "$TRIALS_VENV/bin/python"; then
      echo "[Bootstrap] Reusing verified persistent venv at $TRIALS_VENV"
      return 0
    fi
    echo "[Bootstrap] Cached venv failed check; rebuilding..."
    rm -f "$READY_MARKER"
  fi

  local byte_idx=""
  if curl -sSf --max-time 4 https://bytedpypi.byted.org/simple/ >/dev/null 2>&1; then
    byte_idx="https://bytedpypi.byted.org/simple/"
    echo "[Bootstrap] ByteDPyPI available: $byte_idx"
  elif curl -sSf --max-time 4 https://bytedpypi.tiktok-row.org/simple/ >/dev/null 2>&1; then
    byte_idx="https://bytedpypi.tiktok-row.org/simple/"
    echo "[Bootstrap] ByteDPyPI available: $byte_idx"
  fi

  local pip_idx_args=()
  if [[ -n "$byte_idx" ]]; then
    pip_idx_args=(-i "$byte_idx" --extra-index-url https://pypi.org/simple)
  fi

  create_venv() {
    local dst="$1"
    shift
    rm -rf "$dst"
    if "$PY_SYS" -m venv "$@" "$dst" 2>/dev/null; then
      return 0
    fi
    echo "[Bootstrap] python3 -m venv lacks ensurepip; installing virtualenv into --user..."
    rm -rf "$dst"
    local v_args=(--user --ignore-installed --no-cache-dir --default-timeout=30)
    if [[ -n "$byte_idx" ]]; then
      v_args+=(-i "$byte_idx")
    fi
    "$PY_SYS" -m pip install "${v_args[@]}" virtualenv
    if command -v virtualenv >/dev/null 2>&1; then
      virtualenv -p "$PY_SYS" "$@" "$dst"
    else
      "$PY_SYS" -m virtualenv "$@" "$dst"
    fi
  }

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

  # Check if system torch actually runs Conv3d on this GPU AND is not 2.9.*
  local sys_torch_ver
  sys_torch_ver="$("$PY_SYS" -c "import torch; print(torch.__version__)" 2>/dev/null || echo "none")"
  local sys_ok=0
  if [[ "$sys_torch_ver" != "none" && "$sys_torch_ver" != 2.9.* ]]; then
    echo "[Bootstrap] Testing system torch ($sys_torch_ver) on GPU..."
    if check_torch_cuda "$PY_SYS" 2>&1; then
      sys_ok=1
    else
      echo "[Bootstrap] System torch ($sys_torch_ver) FAILED real GPU Conv3d test (likely missing sm_120 kernels)."
    fi
  fi

  if [[ "$sys_ok" == "1" ]]; then
    echo "[Bootstrap] System torch works on GPU! Creating --system-site-packages venv..."
    create_venv "$TRIALS_VENV" --system-site-packages
    # shellcheck disable=SC1091
    source "$TRIALS_VENV/bin/activate"
    local constraint="/tmp/torch_constraint_$$.txt"
    python -c "import torch; print(f'torch=={torch.__version__.split(\"+\")[0]}')" > "$constraint"
    pip install --default-timeout=60 --retries=2 "${pip_idx_args[@]}" -c "$constraint" "numpy>=1.26,<2.0" "${pkgs[@]}" \
      || pip install --default-timeout=60 --retries=2 "${pip_idx_args[@]}" -c "$constraint" "numpy>=1.26,<2.3" "${pkgs[@]}"
    rm -f "$constraint"
    verify_full_stack "$TRIALS_VENV/bin/python"
    touch "$READY_MARKER"
    return 0
  fi

  # Isolated venv with upstream sm_120-capable PyTorch!
  echo "[Bootstrap] Building clean isolated venv with sm_120-capable PyTorch at $TRIALS_VENV ..."
  create_venv "$TRIALS_VENV"
  # shellcheck disable=SC1091
  source "$TRIALS_VENV/bin/activate"

  local installed_torch=0
  # Try candidates in order of speed & sm_120 + nnunetv2==2.8.1 compatibility:
  # 1) ByteDPyPI torch==2.8.0 (cu128 includes sm_120, 345 MB/s internal mirror!)
  # 2) PyTorch official cu128 torch==2.8.0
  # 3) PyTorch official cu129 torch==2.8.0
  # 4) PyTorch official cu130 torch==2.10.0 (native CUDA 13.0 / Blackwell sm_120)
  for spec in \
    "${byte_idx}|torch==2.8.0|torchvision==0.23.0" \
    "https://download.pytorch.org/whl/cu128|torch==2.8.0|torchvision==0.23.0" \
    "https://download.pytorch.org/whl/cu129|torch==2.8.0|torchvision==0.23.0" \
    "https://download.pytorch.org/whl/cu130|torch==2.10.0|torchvision" \
    "https://pypi.org/simple|torch==2.8.0|torchvision==0.23.0"; do
    IFS='|' read -r idx tpkg tvpkg <<< "$spec"
    [[ -z "$idx" ]] && continue
    echo "[Bootstrap] Trying $tpkg from $idx ..."
    if pip install --default-timeout=90 --retries=2 --index-url "$idx" "$tpkg" "$tvpkg"; then
      if check_torch_cuda "$TRIALS_VENV/bin/python"; then
        installed_torch=1
        echo "[Bootstrap] SUCCESS with $tpkg from $idx!"
        break
      else
        echo "[Bootstrap] $tpkg from $idx installed but lacks working GPU kernels; uninstalling..."
        pip uninstall -y torch torchvision || true
      fi
    fi
  done

  if [[ "$installed_torch" != "1" ]]; then
    echo "[Bootstrap] FATAL: No PyTorch wheel passed Conv3d check on this GPU!" >&2
    return 1
  fi

  local constraint="/tmp/torch_constraint_$$.txt"
  python -c "import torch; print(f'torch=={torch.__version__.split(\"+\")[0]}')" > "$constraint"
  pip install --default-timeout=90 --retries=2 "${pip_idx_args[@]}" -c "$constraint" "numpy>=1.26,<2.0" "${pkgs[@]}" \
    || pip install --default-timeout=90 --retries=2 "${pip_idx_args[@]}" -c "$constraint" "numpy>=1.26,<2.3" "${pkgs[@]}"
  rm -f "$constraint"

  verify_full_stack "$TRIALS_VENV/bin/python"
  touch "$READY_MARKER"
}

LOCK_FILE="/tmp/.trials_py311_sm120.lock"
ACTIVE_VENV_FILE="/tmp/.trials_active_venv_$$"
rm -f "$ACTIVE_VENV_FILE"
if command -v flock >/dev/null 2>&1; then
  (
    flock -w 1800 9
    setup_venv
    printf '%s\n' "$TRIALS_VENV" > "$ACTIVE_VENV_FILE"
  ) 9>"$LOCK_FILE"
  if [[ -s "$ACTIVE_VENV_FILE" ]]; then
    export TRIALS_VENV="$(cat "$ACTIVE_VENV_FILE")"
  fi
  rm -f "$ACTIVE_VENV_FILE"
else
  setup_venv
fi

# shellcheck disable=SC1091
source "$TRIALS_VENV/bin/activate"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "$SCRIPT_DIR/env.sh"

python "$REPO_ROOT/scripts/register_trainers.py"

echo "[Bootstrap] READY! python=$(which python) | REPO_ROOT=$REPO_ROOT | TRIALS_DATA_DIR=$TRIALS_DATA_DIR | TRIALS_WORK_DIR=$TRIALS_WORK_DIR"
