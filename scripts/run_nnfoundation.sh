#!/usr/bin/env bash
# Pretrained 3D Radiology Foundation Model Fine-Tuning Pipeline (MIC-DKFZ nnU-Net 2.9.0 + nnssl)
# Models:
#   - MIC-DKFZ/nnFoundationCNN (102M ResEnc-L, CC-BY-SA-4.0, SSL on 2.1M 3D CT/MRI/PET, arXiv:2609.26924)
#   - MIC-DKFZ/nnFoundationViT (674M Primus 3D ViT, SSL on 2.1M 3D volumes)
# Datasets (100% symlinked isolated IDs — zero write conflict with concurrent jobs!):
#   - Dataset505_TriALS_Venous_SSL       (Full native CT raw HU -> symlink of Dataset501)
#   - Dataset507_TriALS_LiverRaw_SSL     (Liver-cropped +25mm raw HU -> symlink of Dataset504)
#   - Dataset508_TriALS_LiverSDM_SSL     (Liver-cropped +25mm 4-ch MW+SDM -> symlink of Dataset503)
# Evaluates every finished model on the FULL NATIVE TriALS CT grid via unmodified `evaluate.py`
# + inner 4-fold CV Hysteresis v2/v3 + LiverGate 10mm + Cross-Family (CNN + ViT + Track A) Ensembles!
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
export REPO_ROOT
export TRIALS_BN_ROOT="${TRIALS_BN_ROOT:-/mnt/bn/videocut-dreamina/lrz}"
export TRIALS_WORK_DIR="${TRIALS_WORK_DIR:-/mnt/bn/videocut-dreamina/lrz/ELEC5690-Project/work}"
_RAW_DATA="${TRIALS_DATA_DIR:-/mnt/bn/videocut-dreamina/lrz/hf_models/TriALS}"
if [[ -d "$_RAW_DATA/Dataset_TriALS/imagesTr" ]]; then
  export TRIALS_DATA_DIR="$_RAW_DATA/Dataset_TriALS"
else
  export TRIALS_DATA_DIR="$_RAW_DATA"
fi

export nnUNet_raw="$TRIALS_WORK_DIR/nnUNet_raw"
export nnUNet_preprocessed="$TRIALS_WORK_DIR/nnUNet_preprocessed"
export nnUNet_results="$TRIALS_WORK_DIR/nnUNet_results_ssl"
export nnssl_pretrained_models="$TRIALS_BN_ROOT/pretrained_models"
export HF_HOME="$TRIALS_BN_ROOT/.cache/hf"
export MPLCONFIGDIR="/tmp/matplotlib"
export PYTHONPATH="$REPO_ROOT/src:${PYTHONPATH:-}"
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4

mkdir -p "$nnUNet_raw" "$nnUNet_preprocessed" "$nnUNet_results" "$nnssl_pretrained_models" "$HF_HOME" "$MPLCONFIGDIR"

SSL_VENV="$TRIALS_BN_ROOT/venvs/nnunet_ssl_py311"
READY_MARK="$SSL_VENV/.ready_nnunet290_np213_cu128"
EVAL_PY="/opt/trials_venv/bin/python"
[[ -x "$EVAL_PY" ]] || EVAL_PY="$SSL_VENV/bin/python"

echo "========== [SSL STEP 1] Setting up isolated nnU-Net 2.9.0 (nnssl, numpy 2.1.3) venv =========="
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader || true
if [[ ! -f "$READY_MARK" || ! -x "$SSL_VENV/bin/nnUNetv2_preprocess_like_nnssl" ]]; then
  PY311="$(command -v python3.11 || command -v python3)"
  if [[ ! -x "$SSL_VENV/bin/pip" ]]; then
    "$PY311" -m venv "$SSL_VENV" || "$PY311" -m virtualenv "$SSL_VENV"
  fi
  # Upgrade numpy to 2.1.3 (required by nnunetv2 2.9.0 serialization._torch_safe_globals & np._core checkpoints!)
  printf "torch==2.8.0\ntorchvision==0.23.0\nnumpy==2.1.3\n" > /tmp/ssl_c.txt
  if ! "$SSL_VENV/bin/python" -c "import torch; assert torch.__version__.startswith('2.8.0')" 2>/dev/null; then
    "$SSL_VENV/bin/pip" install --no-cache-dir --default-timeout=90 --retries=4 --upgrade pip setuptools wheel \
      -i https://bytedpypi.byted.org/simple/ || "$SSL_VENV/bin/pip" install --upgrade pip setuptools wheel
    "$SSL_VENV/bin/pip" install --no-cache-dir --default-timeout=90 --retries=4 \
      --index-url https://bytedpypi.byted.org/simple/ torch==2.8.0 torchvision==0.23.0 \
      || "$SSL_VENV/bin/pip" install --no-cache-dir --default-timeout=90 --retries=4 \
        --index-url https://download.pytorch.org/whl/cu128 torch==2.8.0 torchvision==0.23.0
  fi
  "$SSL_VENV/bin/pip" install --no-cache-dir --default-timeout=90 --retries=4 \
    -i https://bytedpypi.byted.org/simple/ -c /tmp/ssl_c.txt --upgrade "numpy==2.1.3"
  if [[ ! -x "$SSL_VENV/bin/nnUNetv2_preprocess_like_nnssl" ]]; then
    "$SSL_VENV/bin/pip" install --no-cache-dir --default-timeout=90 --retries=4 \
      -i https://bytedpypi.byted.org/simple/ -c /tmp/ssl_c.txt \
      scipy==1.14.1 SimpleITK==2.5.8 medpy==0.5.2 \
      "nibabel>=5.0" "scikit-learn>=1.3" "timm>=1.0" "huggingface_hub>=0.25" "tqdm>=4.65" "pandas>=2.0,<3.0"
    "$SSL_VENV/bin/pip" install --no-cache-dir --default-timeout=120 --retries=3 \
      -c /tmp/ssl_c.txt "git+https://github.com/MIC-DKFZ/nnUNet.git" \
      || "$SSL_VENV/bin/pip" install --no-cache-dir --default-timeout=120 --retries=3 \
        --no-build-isolation -c /tmp/ssl_c.txt "git+https://github.com/MIC-DKFZ/nnUNet.git"
  fi
  rm -f /tmp/ssl_c.txt
  "$SSL_VENV/bin/python" -c "
import torch, scipy, numpy, nnunetv2, timm, importlib.metadata
from nnunetv2.utilities.serialization import _torch_safe_globals
sg = _torch_safe_globals()
print('nnunetv2:', importlib.metadata.version('nnunetv2'), 'torch:', torch.__version__, 'numpy:', numpy.__version__, 'scipy:', scipy.__version__, 'safe_globals:', len(sg))
assert hasattr(numpy._core, 'multiarray'), 'numpy._core.multiarray missing!'
assert torch.cuda.is_available()
m = torch.nn.Conv3d(1,4,3,padding=1).cuda()
(m(torch.randn(1,1,16,16,16,device='cuda')).sum()).backward()
print('[OK] sm_120 Conv3d + numpy 2.x nnssl serialization passed!')
"
  touch "$READY_MARK"
fi

# shellcheck disable=SC1091
source "$SSL_VENV/bin/activate"
which nnUNetv2_preprocess_like_nnssl nnUNetv2_train_pretrained nnUNetv2_plan_like_dynamic

echo "========== [SSL STEP 2] Creating isolated symlink datasets (505, 507, 508) =========="
SPLITS="$REPO_ROOT/artifacts/splits_5fold.json"
GT501="$nnUNet_raw/Dataset501_TriALS_Venous/labelsTr"
LIVER_DIR="$TRIALS_WORK_DIR/liver_masks_fast"
EVAL_SSL="$TRIALS_WORK_DIR/eval_ssl"
LOG_DIR="$TRIALS_WORK_DIR/logs"
mkdir -p "$EVAL_SSL" "$LOG_DIR"

symlink_ds() {
  local src="$1" dst="$2"
  [[ -f "$src/dataset.json" ]] || return 1
  if [[ ! -f "$dst/dataset.json" ]]; then
    mkdir -p "$dst/imagesTr" "$dst/labelsTr"
    for f in "$src/imagesTr"/*.nii.gz; do ln -sfn "$f" "$dst/imagesTr/$(basename "$f")"; done
    for f in "$src/labelsTr"/*.nii.gz; do ln -sfn "$f" "$dst/labelsTr/$(basename "$f")"; done
    cp -f "$src/dataset.json" "$dst/dataset.json"
    [[ -f "$src/liver_bboxes.json" ]] && cp -f "$src/liver_bboxes.json" "$dst/liver_bboxes.json"
    echo "[Symlink] $src -> $dst"
  fi
}

symlink_ds "$nnUNet_raw/Dataset501_TriALS_Venous" "$nnUNet_raw/Dataset505_TriALS_Venous_SSL"
HAVE_507=0
if symlink_ds "$nnUNet_raw/Dataset504_TriALS_Venous_Raw_LiverCrop" "$nnUNet_raw/Dataset507_TriALS_LiverRaw_SSL"; then
  HAVE_507=1
fi
HAVE_508=0
if symlink_ds "$nnUNet_raw/Dataset503_TriALS_Venous_MW_LiverSDM" "$nnUNet_raw/Dataset508_TriALS_LiverSDM_SSL"; then
  HAVE_508=1
fi

echo "========== [SSL STEP 3] Inspecting available PretrainedTrainer classes & registering 250ep + Blob variants =========="
python - <<'PY'
import nnunetv2, pkgutil, inspect
from pathlib import Path
pt_dir = Path(nnunetv2.__path__[0]) / "training" / "nnUNetTrainer"
hits = sorted(p for p in pt_dir.rglob("*.py") if "pretrain" in str(p).lower())
print("Pretraining trainer files:", [str(h.relative_to(pt_dir)) for h in hits])
for h in hits:
    txt = h.read_text(encoding="utf-8", errors="ignore")
    classes = [l.strip() for l in txt.splitlines() if l.startswith("class ")]
    if classes:
        print(f"  {h.name}: {classes[:25]}")
PY

# Register our standard custom trainers + clean 250ep & Convex-Blob subclasses of PretrainedTrainer!
python "$REPO_ROOT/scripts/register_trainers.py"
python - <<'PY'
from pathlib import Path
from os.path import join
import inspect, nnunetv2
from nnunetv2.utilities.find_class_by_name import recursive_find_python_class

base_dir = join(nnunetv2.__path__[0], "training", "nnUNetTrainer")
pt_cnn = recursive_find_python_class(base_dir, "PretrainedTrainer", current_module="nnunetv2.training.nnUNetTrainer")
pt_vit = recursive_find_python_class(base_dir, "PretrainedTrainer_Primusx", current_module="nnunetv2.training.nnUNetTrainer")
pt_dyn = recursive_find_python_class(base_dir, "DynamicPretrainedTrainer", current_module="nnunetv2.training.nnUNetTrainer")
print("Found:", pt_cnn, pt_vit, pt_dyn)
if pt_cnn is not None:
    print("PretrainedTrainer.__init__ sig:", inspect.signature(pt_cnn.__init__))
if pt_vit is not None:
    print("PretrainedTrainer_Primusx.__init__ sig:", inspect.signature(pt_vit.__init__))

dst = Path(nnunetv2.__path__[0]) / "training" / "nnUNetTrainer" / "variants" / "trials_g02" / "PretrainedTrainer_TriALS.py"
code = '''"""250-epoch and Blob-Loss variants of nnU-Net 2.9.0 nnssl PretrainedTrainer."""
from __future__ import annotations
import numpy as np
import torch
from os.path import join
import nnunetv2
from nnunetv2.utilities.find_class_by_name import recursive_find_python_class
from nnunetv2.training.loss.deep_supervision import DeepSupervisionWrapper
from trials_g02.nnunet_ext.blob_loss import BlobDiceCELoss

_base = join(nnunetv2.__path__[0], "training", "nnUNetTrainer")
_PT = recursive_find_python_class(_base, "PretrainedTrainer", current_module="nnunetv2.training.nnUNetTrainer")
_PT_VIT = recursive_find_python_class(_base, "PretrainedTrainer_Primusx", current_module="nnunetv2.training.nnUNetTrainer")
_PT_DYN = recursive_find_python_class(_base, "DynamicPretrainedTrainer", current_module="nnunetv2.training.nnUNetTrainer")

if _PT is not None:
    class PretrainedTrainer_TriALS_250ep(_PT):
        def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict, device: torch.device = torch.device("cuda")):
            super().__init__(plans, configuration, fold, dataset_json, device=device)
            self.num_epochs = 250

    class PretrainedTrainer_TriALS_Blob025_250ep(_PT):
        def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict, device: torch.device = torch.device("cuda")):
            super().__init__(plans, configuration, fold, dataset_json, device=device)
            self.num_epochs = 250

        def _build_loss(self):
            base_loss = BlobDiceCELoss(
                blob_weight=0.25, weight_ce=1.0, weight_dice=1.0, blob_bce_weight=0.5,
                roi_margin=6, ignore_label=self.label_manager.ignore_label, additive_blob=False,
            )
            if self.enable_deep_supervision:
                ds_scales = self._get_deep_supervision_scales()
                weights = np.array([1.0 / (2 ** i) for i in range(len(ds_scales))], dtype=np.float64)
                if len(weights) > 1:
                    weights[-1] = 0.0
                weights = weights / weights.sum()
                return DeepSupervisionWrapper(base_loss, weights)
            return base_loss

if _PT_VIT is not None:
    class PretrainedTrainer_Primusx_TriALS_250ep(_PT_VIT):
        def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict, device: torch.device = torch.device("cuda")):
            super().__init__(plans, configuration, fold, dataset_json, device=device)
            self.num_epochs = 250

if _PT_DYN is not None:
    class DynamicPretrainedTrainer_TriALS_Blob025_250ep(_PT_DYN):
        def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict, device: torch.device = torch.device("cuda")):
            super().__init__(plans, configuration, fold, dataset_json, device=device)
            self.num_epochs = 250

        def _build_loss(self):
            base_loss = BlobDiceCELoss(
                blob_weight=0.25, weight_ce=1.0, weight_dice=1.0, blob_bce_weight=0.5,
                roi_margin=6, ignore_label=self.label_manager.ignore_label, additive_blob=False,
            )
            if self.enable_deep_supervision:
                ds_scales = self._get_deep_supervision_scales()
                weights = np.array([1.0 / (2 ** i) for i in range(len(ds_scales))], dtype=np.float64)
                if len(weights) > 1:
                    weights[-1] = 0.0
                weights = weights / weights.sum()
                return DeepSupervisionWrapper(base_loss, weights)
            return base_loss
'''
dst.write_text(code, encoding="utf-8")
for cname in ("PretrainedTrainer_TriALS_250ep", "PretrainedTrainer_TriALS_Blob025_250ep", "PretrainedTrainer_Primusx_TriALS_250ep", "DynamicPretrainedTrainer_TriALS_Blob025_250ep"):
    print("  Registered:", cname, "->", recursive_find_python_class(base_dir, cname, current_module="nnunetv2.training.nnUNetTrainer"))
PY

echo "========== [SSL STEP 4] Downloading & Preprocessing MIC-DKFZ/nnFoundationCNN & nnFoundationViT =========="
# Pre-plan base nnUNetPlans.json on 505, 507, 508
if [[ ! -f "$nnUNet_preprocessed/Dataset505_TriALS_Venous_SSL/nnUNetPlans.json" ]]; then
  nnUNetv2_extract_fingerprint -d 505 -np 16
  nnUNetv2_plan_experiment -d 505
fi
if (( HAVE_507 == 1 )) && [[ ! -f "$nnUNet_preprocessed/Dataset507_TriALS_LiverRaw_SSL/nnUNetPlans.json" ]]; then
  nnUNetv2_extract_fingerprint -d 507 -np 16
  nnUNetv2_plan_experiment -d 507
fi

CNN_505_PLANS=""
CNN_507_PLANS=""
VIT_507_PLANS=""
VIT_505_PLANS=""

# 1) nnFoundationCNN on Full CT (505)
if [[ ! -f "$nnUNet_preprocessed/Dataset505_TriALS_Venous_SSL/.done_nnf_cnn" ]]; then
  nnUNetv2_preprocess_like_nnssl -d 505 -n nnFoundationCNN \
    -pc https://huggingface.co/MIC-DKFZ/nnFoundationCNN -am like_pretrained -np 16 \
  || nnUNetv2_preprocess_like_nnssl -d 505 -n nnFoundationCNN \
    -pc https://huggingface.co/MIC-DKFZ/nnFoundationCNN -am like_pretrained
  cp -f "$SPLITS" "$nnUNet_preprocessed/Dataset505_TriALS_Venous_SSL/splits_final.json"
  touch "$nnUNet_preprocessed/Dataset505_TriALS_Venous_SSL/.done_nnf_cnn"
fi
CNN_505_PLANS="$(ls -1 "$nnUNet_preprocessed/Dataset505_TriALS_Venous_SSL"/ptPlans*nnFoundationCNN*.json 2>/dev/null | head -n 1 | xargs -r basename | sed 's/\.json$//')"
echo "[SSL] CNN_505_PLANS=$CNN_505_PLANS"

# 2) nnFoundationCNN on Liver-Cropped CT (507)
if (( HAVE_507 == 1 )); then
  if [[ ! -f "$nnUNet_preprocessed/Dataset507_TriALS_LiverRaw_SSL/.done_nnf_cnn" ]]; then
    nnUNetv2_preprocess_like_nnssl -d 507 -n nnFoundationCNN \
      -pc https://huggingface.co/MIC-DKFZ/nnFoundationCNN -am like_pretrained -np 16 \
    || nnUNetv2_preprocess_like_nnssl -d 507 -n nnFoundationCNN \
      -pc https://huggingface.co/MIC-DKFZ/nnFoundationCNN -am like_pretrained
    cp -f "$SPLITS" "$nnUNet_preprocessed/Dataset507_TriALS_LiverRaw_SSL/splits_final.json"
    touch "$nnUNet_preprocessed/Dataset507_TriALS_LiverRaw_SSL/.done_nnf_cnn"
  fi
  CNN_507_PLANS="$(ls -1 "$nnUNet_preprocessed/Dataset507_TriALS_LiverRaw_SSL"/ptPlans*nnFoundationCNN*.json 2>/dev/null | head -n 1 | xargs -r basename | sed 's/\.json$//')"
  echo "[SSL] CNN_507_PLANS=$CNN_507_PLANS"

  # 3) nnFoundationViT (674M Primus 3D ViT!) on Liver-Cropped CT (507)
  if [[ ! -f "$nnUNet_preprocessed/Dataset507_TriALS_LiverRaw_SSL/.done_nnf_vit" ]]; then
    if nnUNetv2_preprocess_like_nnssl -d 507 -n nnFoundationViT \
      -pc https://huggingface.co/MIC-DKFZ/nnFoundationViT -am like_pretrained -np 16 \
    || nnUNetv2_preprocess_like_nnssl -d 507 -n nnFoundationViT \
      -pc https://huggingface.co/MIC-DKFZ/nnFoundationViT -am like_pretrained; then
      cp -f "$SPLITS" "$nnUNet_preprocessed/Dataset507_TriALS_LiverRaw_SSL/splits_final.json"
      touch "$nnUNet_preprocessed/Dataset507_TriALS_LiverRaw_SSL/.done_nnf_vit"
    else
      echo "[SSL WARN] nnFoundationViT preprocess on 507 failed; continuing."
    fi
  fi
  VIT_507_PLANS="$(ls -1 "$nnUNet_preprocessed/Dataset507_TriALS_LiverRaw_SSL"/ptPlans*nnFoundationViT*.json 2>/dev/null | head -n 1 | xargs -r basename | sed 's/\.json$//')"
  echo "[SSL] VIT_507_PLANS=$VIT_507_PLANS"
fi

# 4) nnFoundationViT on Full CT (505)
if [[ ! -f "$nnUNet_preprocessed/Dataset505_TriALS_Venous_SSL/.done_nnf_vit" ]]; then
  if nnUNetv2_preprocess_like_nnssl -d 505 -n nnFoundationViT \
    -pc https://huggingface.co/MIC-DKFZ/nnFoundationViT -am like_pretrained -np 16 \
  || nnUNetv2_preprocess_like_nnssl -d 505 -n nnFoundationViT \
    -pc https://huggingface.co/MIC-DKFZ/nnFoundationViT -am like_pretrained; then
    cp -f "$SPLITS" "$nnUNet_preprocessed/Dataset505_TriALS_Venous_SSL/splits_final.json"
    touch "$nnUNet_preprocessed/Dataset505_TriALS_Venous_SSL/.done_nnf_vit"
  fi
fi
VIT_505_PLANS="$(ls -1 "$nnUNet_preprocessed/Dataset505_TriALS_Venous_SSL"/ptPlans*nnFoundationViT*.json 2>/dev/null | head -n 1 | xargs -r basename | sed 's/\.json$//')"
echo "[SSL] VIT_505_PLANS=$VIT_505_PLANS"

# 5) Also check exact 300ep/250ep/150ep built-in trainers fallback
read -r TR_CNN TR_CNN_BLOB TR_VIT < <(python - <<'PY'
import nnunetv2
from os.path import join
from nnunetv2.utilities.find_class_by_name import recursive_find_python_class
b = join(nnunetv2.__path__[0], "training", "nnUNetTrainer")
f = lambda name: recursive_find_python_class(b, name, current_module="nnunetv2.training.nnUNetTrainer") is not None
tc = next((c for c in ("PretrainedTrainer_TriALS_250ep", "PretrainedTrainer_300ep", "PretrainedTrainer_150ep", "PretrainedTrainer") if f(c)), "PretrainedTrainer")
tb = next((c for c in ("PretrainedTrainer_TriALS_Blob025_250ep", "PretrainedTrainer_TriALS_250ep", "PretrainedTrainer_300ep", "PretrainedTrainer") if f(c)), tc)
tv = next((c for c in ("PretrainedTrainer_Primusx_150ep", "PretrainedTrainer_Primusx_TriALS_250ep", "PretrainedTrainer_Primusx_300ep", "PretrainedTrainer_Primusx") if f(c)), tc)
print(tc, tb, tv)
PY
)
echo "[SSL] Selected trainers: TR_CNN=$TR_CNN | TR_CNN_BLOB=$TR_CNN_BLOB | TR_VIT=$TR_VIT"

# Quick helper: run 4 GPUs in parallel with heartbeat
export nnUNet_n_proc_DA=6
export nnUNet_compile=false
ts="$(date -u '+%Y%m%d_%H%M%S')"

CMD0="sleep 0 && nnUNetv2_train_pretrained 505 3d_fullres 0 -p $CNN_505_PLANS -tr $TR_CNN --npz"
if [[ -n "$CNN_507_PLANS" ]]; then
  CMD1="sleep 6 && nnUNetv2_train_pretrained 507 3d_fullres 0 -p $CNN_507_PLANS -tr $TR_CNN --npz"
  CMD3="sleep 18 && (nnUNetv2_train_pretrained 507 3d_fullres 0 -p $CNN_507_PLANS -tr $TR_CNN_BLOB --npz || nnUNetv2_train_pretrained 505 3d_fullres 0 -p $CNN_505_PLANS -tr $TR_CNN_BLOB --npz)"
else
  CMD1="sleep 6 && nnUNetv2_train_pretrained 505 3d_fullres 0 -p $CNN_505_PLANS -tr $TR_CNN_BLOB --npz"
  CMD3="sleep 18 && nnUNetv2_train_pretrained 505 3d_fullres 1 -p $CNN_505_PLANS -tr $TR_CNN --npz"
fi

if [[ -n "$VIT_507_PLANS" ]]; then
  CMD2="sleep 12 && (nnUNetv2_train_pretrained 507 3d_fullres 0 -p $VIT_507_PLANS -tr $TR_VIT --npz || nnUNetv2_train_pretrained 507 3d_fullres 0 -p $VIT_507_PLANS -tr PretrainedTrainer_Primusx_150ep --npz)"
  if [[ -n "$VIT_505_PLANS" ]]; then
    CMD2="$CMD2 && nnUNetv2_train_pretrained 505 3d_fullres 0 -p $VIT_505_PLANS -tr $TR_VIT --npz"
  fi
elif [[ -n "$VIT_505_PLANS" ]]; then
  CMD2="sleep 12 && nnUNetv2_train_pretrained 505 3d_fullres 0 -p $VIT_505_PLANS -tr $TR_VIT --npz"
else
  CMD2="sleep 12 && nnUNetv2_train_pretrained 505 3d_fullres 0 -p $CNN_505_PLANS -tr $TR_CNN --from_scratch --npz"
fi

echo "========== [SSL STEP 5] Launching 4xB40 Foundation Model Fine-Tuning =========="
CMDS=("$CMD0" "$CMD1" "$CMD2" "$CMD3")
PIDS=()
LOGS=()
for i in 0 1 2 3; do
  lf="$LOG_DIR/ssl_slot${i}_gpu${i}_${ts}.log"
  LOGS+=("$lf")
  echo "  -> GPU $i | $lf | ${CMDS[$i]}"
  (
    export CUDA_VISIBLE_DEVICES="$i"
    eval "${CMDS[$i]}"
  ) >"$lf" 2>&1 &
  PIDS+=("$!")
done

while true; do
  alive=0
  for pid in "${PIDS[@]}"; do kill -0 "$pid" 2>/dev/null && alive=$((alive + 1)); done
  echo "--- [HEARTBEAT $(date -u '+%H:%M:%S UTC') | nnfoundation_ssl | alive=$alive/4] ---"
  nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.total,temperature.gpu --format=csv,noheader 2>/dev/null || true
  for i in 0 1 2 3; do
    st="DONE"; kill -0 "${PIDS[$i]}" 2>/dev/null && st="RUN "
    ll="$(grep -E "Epoch |train_loss|Pseudo dice|loaded|ERROR|Error|Traceback|Exception|Yayy" "${LOGS[$i]}" 2>/dev/null | tail -n 2 | tr '\n' ' ' | cut -c1-220 || true)"
    [[ -z "$ll" ]] && ll="$(tail -n 1 "${LOGS[$i]}" 2>/dev/null | cut -c1-220 || true)"
    echo "  [slot $i $st] $ll"
  done
  (( alive == 0 )) && break
  sleep 120
done

for i in 0 1 2 3; do
  if ! wait "${PIDS[$i]}"; then
    echo "!!! [SSL] slot $i FAILED! Tail of ${LOGS[$i]}:"
    tail -n 60 "${LOGS[$i]}" || true
  else
    echo "+++ [SSL] slot $i SUCCEEDED (${LOGS[$i]})"
  fi
done

echo "========== [SSL STEP 6] Native-Grid Uncrop + Official Unmodified Evaluation =========="
eval_dir() {
  local tag="$1" vdir="$2"
  [[ -f "$vdir/summary.json" ]] || return 0
  local ob="$EVAL_SSL/${tag}_fold0"
  if [[ ! -f "$ob/official/metrics.csv" ]]; then
    "$EVAL_PY" -m trials_g02.eval.official_eval --splits-json "$SPLITS" --fold 0 \
      --pred-dir "$vdir" --gt-dir "$GT501" --metrics-dir "$ob/official" || true
    "$EVAL_PY" -m trials_g02.eval.diagnostics --splits-json "$SPLITS" --fold 0 \
      --pred-dir "$vdir" --gt-dir "$GT501" --out-dir "$ob/diagnostics" || true
  fi
  for preset in v2 v3; do
    if ls "$vdir"/*.npz >/dev/null 2>&1 && [[ ! -f "$ob/calibrated_${preset}/nested_oof_official_metrics/metrics.csv" ]]; then
      "$EVAL_PY" -m trials_g02.postprocess.calibrate --splits "$SPLITS" --fold 0 --inner-k 4 \
        --grid-preset "$preset" --workers 8 --prob-dir "$vdir" --gt-dir "$GT501" \
        --out-dir "$ob/calibrated_${preset}" || true
      "$EVAL_PY" -m trials_g02.eval.diagnostics --splits-json "$SPLITS" --fold 0 \
        --pred-dir "$ob/calibrated_${preset}/nested_oof_predictions" --gt-dir "$GT501" \
        --out-dir "$ob/diagnostics_${preset}" || true
    fi
  done
  if (( $(ls -1 "$LIVER_DIR"/TriALS-*.nii.gz 2>/dev/null | wc -l || true) >= 80 )) && [[ -d "$ob/calibrated_v3/nested_oof_predictions" ]]; then
    "$EVAL_PY" "$REPO_ROOT/scripts/eval_liver_gate.py" --mode gate --splits-json "$SPLITS" --fold 0 \
      --gt-dir "$GT501" --liver-dir "$LIVER_DIR" --pred-dir "$ob/calibrated_v3/nested_oof_predictions" \
      --dilate-mm 10.0 --out-dir "$ob/gate10_v3" || true
  fi
}

# Full-CT 505 evaluations
for sj in "$nnUNet_results/Dataset505_TriALS_Venous_SSL"/*/fold_0/validation/summary.json; do
  [[ -f "$sj" ]] || continue
  vdir="$(dirname "$sj")"
  tag="SSL505_$(basename "$(dirname "$(dirname "$vdir")")")"
  eval_dir "$tag" "$vdir"
done

# Liver-cropped 507 evaluations (uncrop back to EXACT full native CT grid first!)
BB507="$nnUNet_raw/Dataset507_TriALS_LiverRaw_SSL/liver_bboxes.json"
for sj in "$nnUNet_results/Dataset507_TriALS_LiverRaw_SSL"/*/fold_0/validation/summary.json; do
  [[ -f "$sj" ]] || continue
  vdir="$(dirname "$sj")"
  ctag="$(basename "$(dirname "$(dirname "$vdir")")")"
  unc="$EVAL_SSL/uncropped/DS507__${ctag}"
  if [[ ! -f "$unc/summary.json" ]]; then
    python "$REPO_ROOT/scripts/uncrop_predictions.py" \
      --src-dir "$vdir" --bbox-json "$BB507" --native-gt-dir "$GT501" --out-dir "$unc" || true
  fi
  eval_dir "SSL507_UNCROP_${ctag}" "$unc"
done

# Print SSL ranked summary vs Wave 4a Track A anchors!
python - <<'PY'
import os
from pathlib import Path
from trials_g02.eval.official_eval import compute_course_ranks, parse_official_metrics_csv
work = Path(os.environ["TRIALS_WORK_DIR"])
methods = {}
for base_name in ("eval_ssl", "eval_trackb"):
    bd = work / base_name
    if not bd.exists():
        continue
    for mcsv in sorted(bd.rglob("metrics.csv")):
        label = f"{base_name}/" + "/".join(mcsv.relative_to(bd).parts[:-1])
        try:
            methods[label] = parse_official_metrics_csv(mcsv)
        except Exception:
            pass
anchors = {
    "[TrackA] B0_raw": work / "eval_ablation/B0_fold0/official/metrics.csv",
    "[TrackA] M5L_raw_b025_v2": work / "eval_ablation/M5_ResEncL_raw_b025_fold0/hysteresis_v2_innercv/nested_oof_official_metrics/metrics.csv",
    "[TrackA] M5L_b05_v2": work / "eval_ablation/M5_ResEncL_b05_fold0/hysteresis_v2_innercv/nested_oof_official_metrics/metrics.csv",
    "[TrackA] ENS_5m_v3 (#1)": work / "eval_ablation/ENS_M5Lraw_M5Lrawb025_M5Lb05_B2L_M3_fold0/calibrated_v3/nested_oof_official_metrics/metrics.csv",
}
for k, p in anchors.items():
    if p.exists():
        methods[k] = parse_official_metrics_csv(p)
if methods:
    ranked = compute_course_ranks(methods)
    cols = [("lesion_dice_per_case","Dice/c"),("lesion_dice","LesDice"),("lesion_precision","Prec>.5"),("lesion_precision_greater_zero","Prec>0"),("lesion_recall","Rec>.5"),("lesion_recall_greater_zero","Rec>0")]
    lines = ["# Pretrained Foundation Models (nnFoundationCNN/ViT) & Track B Summary", "", "| Run | " + " | ".join(h for _,h in cols) + " | Mean6 | MeanRank |", "| :--- | " + " | ".join("---:" for _ in cols) + " | ---: | ---: |"]
    for name, vals in ranked.items():
        m6 = sum(vals[k] for k,_ in cols)/6.0
        lines.append(f"| `{name}` | " + " | ".join(f"{vals[k]:.4f}" for k,_ in cols) + f" | {m6:.4f} | {vals['mean_rank']:.3f} |")
    txt = "\n".join(lines) + "\n"
    print(txt)
    (work / "SSL_TRACKB_SUMMARY.md").write_text(txt, encoding="utf-8")
PY

echo "========== [NNFOUNDATION SSL COMPLETE] $(date -u '+%Y-%m-%d %H:%M:%S UTC') =========="
