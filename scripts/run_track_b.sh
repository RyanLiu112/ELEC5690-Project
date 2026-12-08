#!/usr/bin/env bash
# Track B (Pretrained 3D Foundation Models + TotalSegmentator Liver-ROI SDM) +
# Tier-0 (Official TriALS 4-Phase 320-Scan Self-Auxiliary Pretraining) 4xB40 Pipeline.
#
# Completely isolated Dataset IDs (503, 504, 505, 506) & results/eval folders (`eval_trackb`)
# so it safely runs in parallel with Track A jobs without any write conflict!
# Every cropped model is losslessly uncropped back to the FULL native TriALS CT grid before
# calling unmodified official `vendor/trials_eval/evaluate.py`.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "$SCRIPT_DIR/merlin_bootstrap.sh"

export TOTALSEG_HOME_DIR="${TOTALSEG_HOME_DIR:-$TRIALS_BN_ROOT/.cache/totalseg}"
export nnssl_pretrained_models="${nnssl_pretrained_models:-$TRIALS_BN_ROOT/pretrained_models}"
export HF_HOME="${HF_HOME:-$TRIALS_BN_ROOT/.cache/hf}"
mkdir -p "$TOTALSEG_HOME_DIR" "$nnssl_pretrained_models" "$HF_HOME"

GT501="$nnUNet_raw/Dataset501_TriALS_Venous/labelsTr"
SPLITS="$REPO_ROOT/artifacts/splits_5fold.json"
SPLITS_LOCO="$REPO_ROOT/artifacts/splits_loco_egypt2china.json"
LIVER_DIR="$TRIALS_WORK_DIR/liver_masks_fast"
TB_EVAL="$TRIALS_WORK_DIR/eval_trackb"
LOG_DIR="$TRIALS_WORK_DIR/logs"
mkdir -p "$LIVER_DIR" "$TB_EVAL" "$LOG_DIR"

MARGIN_MM="${LIVER_MARGIN_MM:-25.0}"
TS_VENV="$TRIALS_BN_ROOT/venvs/totalseg_py311"
TS_READY=0

echo "========== [STEP 1] TotalSegmentator Liver Masks (80/80, 4-GPU parallel) =========="
have_masks="$(ls -1 "$LIVER_DIR"/TriALS-*.nii.gz 2>/dev/null | wc -l || true)"
if (( have_masks >= 80 )); then
  echo "[TotalSeg] All 80 liver masks already cached in $LIVER_DIR!"
  TS_READY=1
else
  if [[ ! -x "$TS_VENV/bin/TotalSegmentator" ]]; then
    echo "[TotalSeg] Creating isolated venv at $TS_VENV (avoids nnunetv2 version conflict)..."
    PY311="$(command -v python3.11 || command -v python3)"
    if "$PY311" -m venv "$TS_VENV" 2>/dev/null || "$PY311" -m virtualenv "$TS_VENV" 2>/dev/null; then
      "$TS_VENV/bin/pip" install --no-cache-dir --default-timeout=90 --retries=3 \
        --index-url https://bytedpypi.byted.org/simple/ torch==2.8.0 torchvision==0.23.0 \
        || "$TS_VENV/bin/pip" install --no-cache-dir --default-timeout=90 --retries=3 \
          --index-url https://download.pytorch.org/whl/cu128 torch==2.8.0 torchvision==0.23.0 || true
      printf "torch==2.8.0\ntorchvision==0.23.0\n" > /tmp/ts_torch_c.txt
      "$TS_VENV/bin/pip" install --no-cache-dir --default-timeout=90 --retries=3 \
        -i https://bytedpypi.byted.org/simple/ -c /tmp/ts_torch_c.txt TotalSegmentator \
        || "$TS_VENV/bin/pip" install --no-cache-dir --default-timeout=90 --retries=3 \
          -c /tmp/ts_torch_c.txt TotalSegmentator || true
      rm -f /tmp/ts_torch_c.txt
    fi
  fi
  if [[ -x "$TS_VENV/bin/TotalSegmentator" ]]; then
    echo "[TotalSeg] Warming weight cache on 1 case (GPU 0) before 4-GPU parallel extraction..."
    FIRST_CID="$(python -c "from pathlib import Path; from trials_g02.data.audit import discover_cases; print(discover_cases(Path('$TRIALS_DATA_DIR'))[0])")"
    if [[ ! -s "$LIVER_DIR/${FIRST_CID}.nii.gz" ]]; then
      mkdir -p "/tmp/ts_warm_${FIRST_CID}"
      if CUDA_VISIBLE_DEVICES=0 TOTALSEG_HOME_DIR="$TOTALSEG_HOME_DIR" \
        "$TS_VENV/bin/TotalSegmentator" \
        -i "$TRIALS_DATA_DIR/imagesTr/${FIRST_CID}/${FIRST_CID}_venous.nii.gz" \
        -o "/tmp/ts_warm_${FIRST_CID}" \
        --roi_subset liver --fast --device gpu --quiet; then
        mv -f "/tmp/ts_warm_${FIRST_CID}/liver.nii.gz" "$LIVER_DIR/${FIRST_CID}.nii.gz"
        echo "[TotalSeg] Warmup OK: ${FIRST_CID}.nii.gz"
      else
        echo "[TotalSeg WARN] Warmup failed (Zenodo/GitHub may be unreachable); continuing without TotalSeg."
      fi
      rm -rf "/tmp/ts_warm_${FIRST_CID}"
    fi
    if [[ -s "$LIVER_DIR/${FIRST_CID}.nii.gz" ]]; then
      echo "[TotalSeg] Running 4-GPU parallel liver extraction for remaining cases..."
      tpids=()
      for g in 0 1 2 3; do
        (
          export CUDA_VISIBLE_DEVICES="$g"
          export TOTALSEG_HOME_DIR="$TOTALSEG_HOME_DIR"
          python - "$g" "$TRIALS_DATA_DIR" "$LIVER_DIR" "$TS_VENV/bin/TotalSegmentator" <<'PY'
import shutil, subprocess, sys
from pathlib import Path
gpu = int(sys.argv[1])
data_dir = Path(sys.argv[2])
out_dir = Path(sys.argv[3])
ts_bin = sys.argv[4]
cids = sorted(p.name for p in (data_dir / "imagesTr").iterdir() if p.is_dir() and p.name.startswith("TriALS-"))
mine = [c for i, c in enumerate(cids) if i % 4 == gpu]
done = 0
for cid in mine:
    dst = out_dir / f"{cid}.nii.gz"
    if dst.exists() and dst.stat().st_size > 0:
        done += 1
        continue
    tmp = Path(f"/tmp/ts_g{gpu}_{cid}")
    tmp.mkdir(parents=True, exist_ok=True)
    subprocess.run([
        ts_bin, "-i", str(data_dir / "imagesTr" / cid / f"{cid}_venous.nii.gz"),
        "-o", str(tmp), "--roi_subset", "liver", "--fast", "--device", "gpu", "--quiet"
    ], check=True)
    shutil.move(str(tmp / "liver.nii.gz"), str(dst))
    shutil.rmtree(tmp, ignore_errors=True)
    done += 1
    if done % 5 == 0 or done == len(mine):
        print(f"  [TotalSeg GPU {gpu}] {done}/{len(mine)} done", flush=True)
PY
        ) &
        tpids+=("$!")
      done
      for p in "${tpids[@]}"; do wait "$p" || true; done
      have_masks="$(ls -1 "$LIVER_DIR"/TriALS-*.nii.gz 2>/dev/null | wc -l || true)"
      echo "[TotalSeg] Extracted $have_masks / 80 liver masks."
      (( have_masks >= 80 )) && TS_READY=1
    fi
  fi
fi

if (( TS_READY == 1 )); then
  echo "========== [STEP 2] Liver Coverage Audit + Zero-Retraining FP Gate =========="
  if [[ ! -f "$TB_EVAL/liver_coverage_audit.json" ]]; then
    python "$REPO_ROOT/scripts/eval_liver_gate.py" \
      --mode audit --splits-json "$SPLITS" --gt-dir "$GT501" --liver-dir "$LIVER_DIR" --out-dir "$TB_EVAL" || true
  fi
  gpids=()
  run_gate() {
    local tag="$1" pdir="$2" sp_json="$3" mm="$4"
    [[ -d "$pdir" ]] || return 0
    local od="$TB_EVAL/gate_${mm}mm/${tag}"
    [[ -f "$od/official/metrics.csv" ]] && return 0
    python "$REPO_ROOT/scripts/eval_liver_gate.py" \
      --mode gate --splits-json "$sp_json" --fold 0 \
      --gt-dir "$GT501" --liver-dir "$LIVER_DIR" --pred-dir "$pdir" \
      --dilate-mm "$mm" --out-dir "$od" &
    gpids+=("$!")
    if (( ${#gpids[@]} >= 8 )); then
      wait "${gpids[0]}" || true
      gpids=("${gpids[@]:1}")
    fi
  }
  for mm in 10 15; do
    run_gate "B1_raw" "$nnUNet_results/Dataset501_TriALS_Venous/nnUNetTrainer_TriALS_250ep__nnUNetResEncUNetMPlans__3d_fullres/fold_0/validation" "$SPLITS" "$mm"
    run_gate "M3_raw" "$nnUNet_results/Dataset502_TriALS_Venous_MW/nnUNetTrainer_TriALS_InstVolBlob_250ep__nnUNetResEncUNetMPlans__3d_fullres/fold_0/validation" "$SPLITS" "$mm"
    run_gate "B2L_raw" "$nnUNet_results/Dataset501_TriALS_Venous/nnUNetTrainer_TriALS_250ep__nnUNetResEncUNetLPlans__3d_fullres/fold_0/validation" "$SPLITS" "$mm"
    run_gate "M5Lraw_raw" "$nnUNet_results/Dataset501_TriALS_Venous/nnUNetTrainer_TriALS_InstVolBlobRawAdd_250ep__nnUNetResEncUNetLPlans__3d_fullres/fold_0/validation" "$SPLITS" "$mm"
    run_gate "M3_hyst_v2" "$TRIALS_WORK_DIR/eval_ablation/M3_fold0/hysteresis_v2_innercv/nested_oof_predictions" "$SPLITS" "$mm"
    run_gate "M5Lraw_hyst_v2" "$TRIALS_WORK_DIR/eval_ablation/M5_ResEncL_raw_fold0/hysteresis_v2_innercv/nested_oof_predictions" "$SPLITS" "$mm"
    run_gate "ENS_M3_M5Lraw_v3" "$TRIALS_WORK_DIR/eval_ablation/ENS_M3_M5Lraw_fold0/calibrated_v3/nested_oof_predictions" "$SPLITS" "$mm"
    run_gate "ENS_4m_hyb_v3" "$TRIALS_WORK_DIR/eval_ablation/ENS_B2L_M3_M5Lraw_M5Ladd_hybrid_fold0/calibrated_v3/nested_oof_predictions" "$SPLITS" "$mm"
    run_gate "LOCO_B1_raw" "$TRIALS_WORK_DIR/nnUNet_results_loco/Dataset501_TriALS_Venous/nnUNetTrainer_TriALS_250ep__nnUNetResEncUNetMPlans__3d_fullres/fold_0/validation" "$SPLITS_LOCO" "$mm"
    run_gate "LOCO_M3_raw" "$TRIALS_WORK_DIR/nnUNet_results_loco/Dataset502_TriALS_Venous_MW/nnUNetTrainer_TriALS_InstVolBlob_250ep__nnUNetResEncUNetMPlans__3d_fullres/fold_0/validation" "$SPLITS_LOCO" "$mm"
    run_gate "LOCO_M3_zsv2" "$TRIALS_WORK_DIR/eval_loco/M3_hyst_v2_zeroshot/predictions" "$SPLITS_LOCO" "$mm"
  done
  for p in "${gpids[@]}"; do wait "$p" || true; done

  echo "========== [STEP 3A] Preparing Liver-Cropped Dataset503 (MW+SDM) & Dataset504 (Raw) =========="
  python -m trials_g02.data.prepare_nnunet \
    --trials-dir "$TRIALS_DATA_DIR" --nnunet-raw "$nnUNet_raw" \
    --mode multiwindow_liver --liver-mask-dir "$LIVER_DIR" \
    --crop-liver --margin-mm "$MARGIN_MM" --workers 16
  python -m trials_g02.data.prepare_nnunet \
    --trials-dir "$TRIALS_DATA_DIR" --nnunet-raw "$nnUNet_raw" \
    --mode raw_liver --liver-mask-dir "$LIVER_DIR" \
    --crop-liver --margin-mm "$MARGIN_MM" --workers 16

  if [[ ! -f "$nnUNet_preprocessed/Dataset503_TriALS_Venous_MW_LiverSDM/.done_resenc" ]]; then
    nnUNetv2_plan_and_preprocess -d 503 -c 3d_fullres -np 16 -pl nnUNetPlannerResEncM --verify_dataset_integrity
    nnUNetv2_plan_and_preprocess -d 503 -c 3d_fullres -np 16 -pl nnUNetPlannerResEncL
    cp -f "$SPLITS" "$nnUNet_preprocessed/Dataset503_TriALS_Venous_MW_LiverSDM/splits_final.json"
    touch "$nnUNet_preprocessed/Dataset503_TriALS_Venous_MW_LiverSDM/.done_resenc"
  fi
  if [[ ! -f "$nnUNet_preprocessed/Dataset504_TriALS_Venous_Raw_LiverCrop/.done_resenc" ]]; then
    nnUNetv2_plan_and_preprocess -d 504 -c 3d_fullres -np 16 -pl nnUNetPlannerResEncL --verify_dataset_integrity
    cp -f "$SPLITS" "$nnUNet_preprocessed/Dataset504_TriALS_Venous_Raw_LiverCrop/splits_final.json"
    touch "$nnUNet_preprocessed/Dataset504_TriALS_Venous_Raw_LiverCrop/.done_resenc"
  fi
fi

echo "========== [STEP 3B] Preparing Tier-0 4-Phase Dataset506 (320 symlinked scans, patient-grouped) =========="
python "$REPO_ROOT/scripts/prepare_multiphase.py" \
  --trials-dir "$TRIALS_DATA_DIR" --nnunet-raw "$nnUNet_raw" --splits-json "$SPLITS"
if [[ ! -f "$nnUNet_preprocessed/Dataset506_TriALS_4Phase_Raw/.done_resenc" ]]; then
  nnUNetv2_plan_and_preprocess -d 506 -c 3d_fullres -np 16 -pl nnUNetPlannerResEncM
  cp -f "$nnUNet_raw/Dataset506_TriALS_4Phase_Raw/splits_multiphase.json" \
        "$nnUNet_preprocessed/Dataset506_TriALS_4Phase_Raw/splits_final.json"
  touch "$nnUNet_preprocessed/Dataset506_TriALS_4Phase_Raw/.done_resenc"
fi

echo "========== [STEP 3C] Preparing Dataset505 (symlinked raw CT) & Probing MIC-DKFZ/nnFoundation =========="
DS505="$nnUNet_raw/Dataset505_TriALS_Venous_SSL"
if [[ ! -f "$DS505/dataset.json" ]]; then
  mkdir -p "$DS505/imagesTr" "$DS505/labelsTr"
  for f in "$nnUNet_raw/Dataset501_TriALS_Venous/imagesTr"/*.nii.gz; do ln -sfn "$f" "$DS505/imagesTr/$(basename "$f")"; done
  for f in "$nnUNet_raw/Dataset501_TriALS_Venous/labelsTr"/*.nii.gz; do ln -sfn "$f" "$DS505/labelsTr/$(basename "$f")"; done
  cp -f "$nnUNet_raw/Dataset501_TriALS_Venous/dataset.json" "$DS505/dataset.json"
fi

NNF_CNN_READY=0
NNF_CNN_LIVER_READY=0
NNF_VIT_READY=0
NNF_CNN_PLANS=""
NNF_CNN_LIVER_PLANS=""
NNF_VIT_PLANS=""
NNF_CNN_CKPT=""
NNF_VIT_CKPT=""

echo "[nnssl] Available CLI commands:"
ls -1 "$(dirname "$(which python)")"/nnUNetv2_* || true
python -c "import nnunetv2, importlib.metadata; print('nnunetv2 version:', importlib.metadata.version('nnunetv2'))"

# Check if HuggingFace is reachable and nnUNetv2_preprocess_like_nnssl exists
if command -v nnUNetv2_preprocess_like_nnssl >/dev/null 2>&1; then
  echo "[nnssl] nnUNetv2_preprocess_like_nnssl --help:"
  nnUNetv2_preprocess_like_nnssl --help || true
  if command -v nnUNetv2_train_pretrained >/dev/null 2>&1; then
    echo "[nnssl] nnUNetv2_train_pretrained --help:"
    nnUNetv2_train_pretrained --help || true
  fi
  # Ensure base fingerprint + default nnUNetPlans.json exist for 505 (and 504)
  if [[ ! -f "$nnUNet_preprocessed/Dataset505_TriALS_Venous_SSL/nnUNetPlans.json" ]]; then
    nnUNetv2_extract_fingerprint -d 505 -np 16 || true
    nnUNetv2_plan_experiment -d 505 || true
  fi
  # Try preprocessing 505 for nnFoundationCNN (2.1M-scan SSL ResEnc-L, CC-BY-SA-4.0)
  if [[ ! -f "$nnUNet_preprocessed/Dataset505_TriALS_Venous_SSL/.done_nnf_cnn" ]]; then
    if nnUNetv2_preprocess_like_nnssl -d 505 -n nnFoundationCNN -pc https://huggingface.co/MIC-DKFZ/nnFoundationCNN -am like_pretrained -np 16 \
      || nnUNetv2_preprocess_like_nnssl -d 505 -n nnFoundationCNN -pc https://huggingface.co/MIC-DKFZ/nnFoundationCNN -am like_pretrained \
      || nnUNetv2_preprocess_like_nnssl -d 505 -n nnFoundationCNN -pc https://huggingface.co/MIC-DKFZ/nnFoundationCNN; then
      cp -f "$SPLITS" "$nnUNet_preprocessed/Dataset505_TriALS_Venous_SSL/splits_final.json"
      touch "$nnUNet_preprocessed/Dataset505_TriALS_Venous_SSL/.done_nnf_cnn"
    else
      echo "[nnssl WARN] nnFoundationCNN preprocess on 505 failed (see log above)."
    fi
  fi
  if [[ -f "$nnUNet_preprocessed/Dataset505_TriALS_Venous_SSL/.done_nnf_cnn" ]]; then
    NNF_CNN_PLANS="$(ls -1 "$nnUNet_preprocessed/Dataset505_TriALS_Venous_SSL"/*nnFoundationCNN*.json 2>/dev/null | head -n 1 | xargs -r basename | sed 's/\.json$//')"
    [[ -n "$NNF_CNN_PLANS" ]] && NNF_CNN_READY=1
    echo "[nnssl OK] Dataset505 nnFoundationCNN plans = $NNF_CNN_PLANS"
  fi
  # Try preprocessing 504 (liver-cropped!) for nnFoundationCNN
  if (( TS_READY == 1 && NNF_CNN_READY == 1 )); then
    if [[ ! -f "$nnUNet_preprocessed/Dataset504_TriALS_Venous_Raw_LiverCrop/nnUNetPlans.json" ]]; then
      nnUNetv2_plan_experiment -d 504 || true
    fi
    if [[ ! -f "$nnUNet_preprocessed/Dataset504_TriALS_Venous_Raw_LiverCrop/.done_nnf_cnn" ]]; then
      if nnUNetv2_preprocess_like_nnssl -d 504 -n nnFoundationCNN -pc https://huggingface.co/MIC-DKFZ/nnFoundationCNN -am like_pretrained -np 16 \
        || nnUNetv2_preprocess_like_nnssl -d 504 -n nnFoundationCNN -pc https://huggingface.co/MIC-DKFZ/nnFoundationCNN -am like_pretrained \
        || nnUNetv2_preprocess_like_nnssl -d 504 -n nnFoundationCNN -pc https://huggingface.co/MIC-DKFZ/nnFoundationCNN; then
        cp -f "$SPLITS" "$nnUNet_preprocessed/Dataset504_TriALS_Venous_Raw_LiverCrop/splits_final.json"
        touch "$nnUNet_preprocessed/Dataset504_TriALS_Venous_Raw_LiverCrop/.done_nnf_cnn"
      fi
    fi
    if [[ -f "$nnUNet_preprocessed/Dataset504_TriALS_Venous_Raw_LiverCrop/.done_nnf_cnn" ]]; then
      NNF_CNN_LIVER_PLANS="$(ls -1 "$nnUNet_preprocessed/Dataset504_TriALS_Venous_Raw_LiverCrop"/*nnFoundationCNN*.json 2>/dev/null | head -n 1 | xargs -r basename | sed 's/\.json$//')"
      [[ -n "$NNF_CNN_LIVER_PLANS" ]] && NNF_CNN_LIVER_READY=1
      echo "[nnssl OK] Dataset504 nnFoundationCNN plans = $NNF_CNN_LIVER_PLANS"
    fi
  fi
  # Try preprocessing 505 for nnFoundationViT (674M Primus 3D ViT!)
  if [[ ! -f "$nnUNet_preprocessed/Dataset505_TriALS_Venous_SSL/.done_nnf_vit" ]]; then
    if nnUNetv2_preprocess_like_nnssl -d 505 -n nnFoundationViT -pc https://huggingface.co/MIC-DKFZ/nnFoundationViT -am like_pretrained -np 16 \
      || nnUNetv2_preprocess_like_nnssl -d 505 -n nnFoundationViT -pc https://huggingface.co/MIC-DKFZ/nnFoundationViT -am like_pretrained \
      || nnUNetv2_preprocess_like_nnssl -d 505 -n nnFoundationViT -pc https://huggingface.co/MIC-DKFZ/nnFoundationViT; then
      cp -f "$SPLITS" "$nnUNet_preprocessed/Dataset505_TriALS_Venous_SSL/splits_final.json"
      touch "$nnUNet_preprocessed/Dataset505_TriALS_Venous_SSL/.done_nnf_vit"
    else
      echo "[nnssl WARN] nnFoundationViT preprocess on 505 failed; will fall back cleanly."
    fi
  fi
  if [[ -f "$nnUNet_preprocessed/Dataset505_TriALS_Venous_SSL/.done_nnf_vit" ]]; then
    NNF_VIT_PLANS="$(ls -1 "$nnUNet_preprocessed/Dataset505_TriALS_Venous_SSL"/*nnFoundationViT*.json 2>/dev/null | head -n 1 | xargs -r basename | sed 's/\.json$//')"
    [[ -n "$NNF_VIT_PLANS" ]] && NNF_VIT_READY=1
    echo "[nnssl OK] Dataset505 nnFoundationViT plans = $NNF_VIT_PLANS"
  fi
else
  echo "[nnssl] nnUNetv2_preprocess_like_nnssl not built into nnunetv2==2.8.1; probing HF checkpoint & available pretrained trainers..."
  python - <<'PY' || true
import nnunetv2, pkgutil
from pathlib import Path
p = Path(nnunetv2.__path__[0]) / "training" / "nnUNetTrainer"
hits = [str(x.relative_to(p)) for x in p.rglob("*.py") if "pretrain" in x.name.lower() or "ssl" in x.name.lower()]
print("Pretrain trainer files in nnunetv2:", hits)
PY
fi

# Discover exact 250ep PretrainedTrainer class name if available
PT_TRAINER="PretrainedTrainer_250epochs"
PT_VIT_TRAINER="PretrainedTrainer_250epochs"
if (( NNF_CNN_READY == 1 || NNF_VIT_READY == 1 )); then
  read -r PT_TRAINER PT_VIT_TRAINER < <(python - <<'PY'
import nnunetv2
from os.path import join
from nnunetv2.utilities.find_class_by_name import recursive_find_python_class
base = join(nnunetv2.__path__[0], "training", "nnUNetTrainer")
cands_cnn = [
    "nnUNetTrainer_250epochs_Pretrained",
    "PretrainedTrainer_250epochs",
    "PretrainedTrainer",
    "nnUNetTrainer_TriALS_InstVolBlob_FT250ep",
]
cands_vit = [
    "PretrainedPrimusTrainer_250epochs",
    "PretrainedViTTrainer_250epochs",
    "PretrainedTrainer_250epochs",
    "PretrainedTrainer",
]
pick_c = next((c for c in cands_cnn if recursive_find_python_class(base, c, current_module="nnunetv2.training.nnUNetTrainer")), "PretrainedTrainer")
pick_v = next((c for c in cands_vit if recursive_find_python_class(base, c, current_module="nnunetv2.training.nnUNetTrainer")), pick_c)
print(pick_c, pick_v)
PY
  )
  echo "[nnssl] Selected pretrained trainers: CNN=$PT_TRAINER | ViT=$PT_VIT_TRAINER"
  # Also dump exact pretrained checkpoint paths cached in nnssl_pretrained_models
  ls -la "$nnssl_pretrained_models" || true
  NNF_CNN_CKPT="$(find "$nnssl_pretrained_models" -maxdepth 4 -iname "*checkpoint*.pth" -o -iname "*.ckpt" 2>/dev/null | grep -i -E "cnn|foundation" | head -n 1 || true)"
  NNF_VIT_CKPT="$(find "$nnssl_pretrained_models" -maxdepth 4 -iname "*checkpoint*.pth" -o -iname "*.ckpt" 2>/dev/null | grep -i "vit" | head -n 1 || true)"
fi

# Register lightweight 250ep subclasses of PretrainedTrainer dynamically if only 1000ep exists!
if [[ "$PT_TRAINER" == "PretrainedTrainer" ]]; then
  python - <<'PY' || true
from pathlib import Path
import nnunetv2
dst = Path(nnunetv2.__path__[0]) / "training" / "nnUNetTrainer" / "variants" / "trials_g02" / "nnUNetTrainer_TriALS_SSL.py"
code = """import torch
from nnunetv2.utilities.find_class_by_name import recursive_find_python_class
import nnunetv2
from os.path import join
_base = recursive_find_python_class(join(nnunetv2.__path__[0], 'training', 'nnUNetTrainer'), 'PretrainedTrainer', current_module='nnunetv2.training.nnUNetTrainer')
if _base is not None:
    class PretrainedTrainer_TriALS_250ep(_base):
        def __init__(self, plans, configuration, fold, dataset_json, device=torch.device('cuda')):
            super().__init__(plans, configuration, fold, dataset_json, device=device)
            self.num_epochs = 250
"""
dst.write_text(code, encoding="utf-8")
from nnunetv2.utilities.find_class_by_name import recursive_find_python_class
from os.path import join
ok = recursive_find_python_class(join(nnunetv2.__path__[0], "training", "nnUNetTrainer"), "PretrainedTrainer_TriALS_250ep", current_module="nnunetv2.training.nnUNetTrainer")
print("Dynamic PretrainedTrainer_TriALS_250ep:", ok)
PY
  if python -c "import nnunetv2; from os.path import join; from nnunetv2.utilities.find_class_by_name import recursive_find_python_class; assert recursive_find_python_class(join(nnunetv2.__path__[0],'training','nnUNetTrainer'),'PretrainedTrainer_TriALS_250ep',current_module='nnunetv2.training.nnUNetTrainer')" 2>/dev/null; then
    PT_TRAINER="PretrainedTrainer_TriALS_250ep"
    [[ "$PT_VIT_TRAINER" == "PretrainedTrainer" ]] && PT_VIT_TRAINER="PretrainedTrainer_TriALS_250ep"
  fi
fi

# Build exact 4-GPU training commands with rock-solid fallbacks (zero GPU ever idle!)
TRAIN_PT_BIN="$(command -v nnUNetv2_train_pretrained || command -v nnUNetv2_train)"

# Slot 0: nnFoundationCNN (full CT 505) -> fallback: TopK-10% ResEnc-L raw (precision ablation!)
if (( NNF_CNN_READY == 1 )); then
  CMD0="$TRAIN_PT_BIN 505 3d_fullres 0 -tr $PT_TRAINER -p $NNF_CNN_PLANS --npz || bash '$REPO_ROOT/scripts/03_run_ablation.sh' M5_ResEncL_raw_topk10"
else
  CMD0="bash '$REPO_ROOT/scripts/03_run_ablation.sh' M5_ResEncL_raw_topk10"
fi

# Slot 1: nnFoundationViT (674M Primus 3D ViT, full CT 505) -> fallback: B2_ResEncL_topk10 + M3_topk10
if (( NNF_VIT_READY == 1 )); then
  CMD1="$TRAIN_PT_BIN 505 3d_fullres 0 -tr $PT_VIT_TRAINER -p $NNF_VIT_PLANS --npz || bash '$REPO_ROOT/scripts/03_run_ablation.sh' B2_ResEncL_topk10"
else
  CMD1="bash '$REPO_ROOT/scripts/03_run_ablation.sh' B2_ResEncL_topk10 && bash '$REPO_ROOT/scripts/03_run_ablation.sh' M3_topk10"
fi

# Slot 2: Liver-Cropped MW + Signed Distance Map (Dataset503, ICLR 2026 AGC) ResEnc-L -> then ResEnc-M
if (( TS_READY == 1 )); then
  CMD2="nnUNetv2_train 503 3d_fullres 0 -tr nnUNetTrainer_TriALS_InstVolBlob_250ep -p nnUNetResEncUNetLPlans --npz && nnUNetv2_train 503 3d_fullres 0 -tr nnUNetTrainer_TriALS_InstVolBlob_250ep -p nnUNetResEncUNetMPlans --npz"
else
  CMD2="bash '$REPO_ROOT/scripts/03_run_ablation.sh' M5_ResEncL_mw_topk10"
fi

# Slot 3: nnFoundationCNN on Liver-Cropped 504 (or scratch ResEnc-L cropped raw!) -> then Tier-0 4-Phase (320 scans!) ResEnc-M raw -> venous FT!
T0_CMD="nnUNetv2_train 506 3d_fullres 0 -tr nnUNetTrainer_TriALS_InstVolRaw_250ep -p nnUNetResEncUNetMPlans --npz && nnUNetv2_train 506 3d_fullres 0 -tr nnUNetTrainer_TriALS_250ep -p nnUNetResEncUNetMPlans --npz"
if (( NNF_CNN_LIVER_READY == 1 )); then
  CMD3="($TRAIN_PT_BIN 504 3d_fullres 0 -tr $PT_TRAINER -p $NNF_CNN_LIVER_PLANS --npz || nnUNetv2_train 504 3d_fullres 0 -tr nnUNetTrainer_TriALS_InstVolRaw_250ep -p nnUNetResEncUNetLPlans --npz) && $T0_CMD"
elif (( TS_READY == 1 )); then
  CMD3="nnUNetv2_train 504 3d_fullres 0 -tr nnUNetTrainer_TriALS_InstVolRaw_250ep -p nnUNetResEncUNetLPlans --npz && $T0_CMD"
else
  CMD3="$T0_CMD"
fi

echo "========== [STEP 4] Launching 4-GPU Track B + Tier-0 Training =========="
echo "  TS_READY=$TS_READY | NNF_CNN_READY=$NNF_CNN_READY | NNF_CNN_LIVER_READY=$NNF_CNN_LIVER_READY | NNF_VIT_READY=$NNF_VIT_READY"
echo "  GPU 0: $CMD0"
echo "  GPU 1: $CMD1"
echo "  GPU 2: $CMD2"
echo "  GPU 3: $CMD3"

bash "$SCRIPT_DIR/run_4gpu_stage.sh" custom "$CMD0" "$CMD1" "$CMD2" "$CMD3" || echo "[WARN] Some Track B slot had non-zero exit; evaluating all finished runs!"

echo "========== [STEP 5] Uncropping Liver-ROI Predictions & Official Native-Grid Evaluation =========="
eval_val_dir() {
  local tag="$1" vdir="$2"
  [[ -f "$vdir/summary.json" ]] || return 0
  local ob="$TB_EVAL/${tag}_fold0"
  if [[ ! -f "$ob/official/metrics.csv" ]]; then
    echo "[TB Eval] Official 6-metric eval: $tag"
    python -m trials_g02.eval.official_eval --splits-json "$SPLITS" --fold 0 \
      --pred-dir "$vdir" --gt-dir "$GT501" --metrics-dir "$ob/official" || true
    python -m trials_g02.eval.diagnostics --splits-json "$SPLITS" --fold 0 \
      --pred-dir "$vdir" --gt-dir "$GT501" --out-dir "$ob/diagnostics" || true
  fi
  for preset in v2 v3; do
    if ls "$vdir"/*.npz >/dev/null 2>&1 && [[ ! -f "$ob/calibrated_${preset}/nested_oof_official_metrics/metrics.csv" ]]; then
      python -m trials_g02.postprocess.calibrate --splits "$SPLITS" --fold 0 --inner-k 4 \
        --grid-preset "$preset" --workers 8 --prob-dir "$vdir" --gt-dir "$GT501" \
        --out-dir "$ob/calibrated_${preset}" || true
      python -m trials_g02.eval.diagnostics --splits-json "$SPLITS" --fold 0 \
        --pred-dir "$ob/calibrated_${preset}/nested_oof_predictions" --gt-dir "$GT501" \
        --out-dir "$ob/diagnostics_${preset}" || true
    fi
  done
  if ls "$vdir"/*.npz >/dev/null 2>&1 && [[ ! -f "$ob/fp_analysis.json" ]]; then
    python "$REPO_ROOT/scripts/analyze_fps.py" --splits-json "$SPLITS" --fold 0 \
      --prob-dir "$vdir" --gt-dir "$GT501" --out "$ob/fp_analysis.json" || true
  fi
}

# Uncrop Dataset503 & Dataset504 validations back to full native CT grid!
for ds_id in 503 504; do
  ds_dir="$(ls -d "$nnUNet_raw/Dataset${ds_id}_"* 2>/dev/null | head -n 1 || true)"
  [[ -n "$ds_dir" && -f "$ds_dir/liver_bboxes.json" ]] || continue
  ds_base="$(basename "$ds_dir")"
  for sj in "$nnUNet_results/$ds_base"/*/fold_0/validation/summary.json; do
    [[ -f "$sj" ]] || continue
    vdir="$(dirname "$sj")"
    cfg_tag="$(basename "$(dirname "$(dirname "$vdir")")")"
    unc="$TB_EVAL/uncropped/${ds_base}__${cfg_tag}"
    if [[ ! -f "$unc/summary.json" ]]; then
      python "$REPO_ROOT/scripts/uncrop_predictions.py" \
        --src-dir "$vdir" --bbox-json "$ds_dir/liver_bboxes.json" \
        --native-gt-dir "$GT501" --out-dir "$unc" || true
    fi
    eval_val_dir "UNCROP_${ds_id}_${cfg_tag}" "$unc"
  done
done

# Evaluate Dataset505 (nnFoundationCNN/ViT full CT) & Dataset506 (Tier-0 4-phase) directly on full native GT!
for ds_id in 505 506; do
  ds_dir="$(ls -d "$nnUNet_results/Dataset${ds_id}_"* 2>/dev/null | head -n 1 || true)"
  [[ -n "$ds_dir" ]] || continue
  for sj in "$ds_dir"/*/fold_0/validation/summary.json; do
    [[ -f "$sj" ]] || continue
    vdir="$(dirname "$sj")"
    cfg_tag="$(basename "$(dirname "$(dirname "$vdir")")")"
    eval_val_dir "DS${ds_id}_${cfg_tag}" "$vdir"
  done
done

# Print dedicated Track B ranked summary!
python - <<'PY'
import os
from pathlib import Path
from trials_g02.eval.official_eval import compute_course_ranks, parse_official_metrics_csv
work = Path(os.environ["TRIALS_WORK_DIR"])
tb = work / "eval_trackb"
methods = {}
for mcsv in sorted(tb.rglob("metrics.csv")):
    label = "/".join(mcsv.relative_to(tb).parts[:-1])
    try:
        methods[label] = parse_official_metrics_csv(mcsv)
    except Exception as e:
        print(f"[warn] {mcsv}: {e}")
# Add key Track A anchors for direct comparison
anchors = {
    "[Anchor] B0_raw": work / "eval_ablation/B0_fold0/official/metrics.csv",
    "[Anchor] B1_raw": work / "eval_ablation/B1_fold0/official/metrics.csv",
    "[Anchor] M3_v2": work / "eval_ablation/M3_fold0/hysteresis_v2_innercv/nested_oof_official_metrics/metrics.csv",
    "[Anchor] M5Lraw_v2": work / "eval_ablation/M5_ResEncL_raw_fold0/hysteresis_v2_innercv/nested_oof_official_metrics/metrics.csv",
    "[Anchor] ENS_M3_M5Lraw_v3": work / "eval_ablation/ENS_M3_M5Lraw_fold0/calibrated_v3/nested_oof_official_metrics/metrics.csv",
    "[Anchor] ENS_4m_hyb_v3": work / "eval_ablation/ENS_B2L_M3_M5Lraw_M5Ladd_hybrid_fold0/calibrated_v3/nested_oof_official_metrics/metrics.csv",
}
for k, p in anchors.items():
    if p.exists():
        methods[k] = parse_official_metrics_csv(p)
if methods:
    ranked = compute_course_ranks(methods)
    cols = [("lesion_dice_per_case","Dice/c"),("lesion_dice","LesDice"),("lesion_precision","Prec>.5"),("lesion_precision_greater_zero","Prec>0"),("lesion_recall","Rec>.5"),("lesion_recall_greater_zero","Rec>0")]
    lines = ["# Track B + Tier-0 Evaluation Summary (vs Track A Anchors)", "", "| Run | " + " | ".join(h for _,h in cols) + " | Mean6 | MeanRank |", "| :--- | " + " | ".join("---:" for _ in cols) + " | ---: | ---: |"]
    for name, vals in ranked.items():
        m6 = sum(vals[k] for k,_ in cols)/6.0
        lines.append(f"| `{name}` | " + " | ".join(f"{vals[k]:.4f}" for k,_ in cols) + f" | {m6:.4f} | {vals['mean_rank']:.3f} |")
    txt = "\n".join(lines) + "\n"
    print(txt)
    (work / "TRACKB_SUMMARY.md").write_text(txt, encoding="utf-8")
PY

echo "========== [TRACK B PIPELINE COMPLETE] $(date -u '+%Y-%m-%d %H:%M:%S UTC') =========="
