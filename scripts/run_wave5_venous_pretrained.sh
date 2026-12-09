#!/usr/bin/env bash
# Wave 5 — 100% Portal-Venous-Only, TA-Approved Pretrained SSL + Liver-ROI Suite (4xB40)
#
# Compliance (TA ruling 2026-12-09 from Xinrui Zhou):
#   - YES: Public pretrained weights (MIC-DKFZ/nnFoundationCNN/ViT) & TotalSegmentator
#          liver cropping, provided all weights & dependencies are packed in Docker.
#   - NO : Non-venous CT phases (arterial/delayed/nocontrast) MUST NOT be used.
#
# Pipeline:
#   Step 0: Purge disallowed Dataset506_TriALS_4Phase_Raw from ByteNAS + run venous-only audit.
#   Step 1: Uncrop & evaluate ALREADY-FINISHED venous Dataset503 (MW+LiverSDM ResEnc-L) &
#           Dataset504 (Raw Liver-Crop ResEnc-L, 0.9005!) + LiverGate 10mm on Wave 4a #1
#           -> prints LIVER_ROI_SUMMARY.md immediately (~6 min after launch!).
#   Step 2: Register non-conflicting PretrainedTrainer_TriALS_W5 subclasses (Blob050, Blob025_TopK10).
#   Step 3: Zero-copy symlink Dataset509_TriALS_LiverRaw_LOCO_SSL (Egypt 60 -> China 20, venous-only).
#   Step 4: 4xB40 parallel training (100% isolated from Jobs #8 and #9!):
#           GPU 0: nnFoundationCNN Full Venous CT (505) + Convex Blob w=0.25 (250ep)
#           GPU 1: nnFoundationCNN Liver-Crop Venous (507) + Convex Blob w=0.50 (250ep)
#           GPU 2: nnFoundationCNN Liver-Crop Venous (507) + Convex Blob w=0.25 + TopK-10% CE (250ep)
#           GPU 3: Finish venous Dataset503 ResEnc-M (--c, ~1.8h) -> nnFoundationCNN LOCO OOD (509, 250ep)
#   Step 5: Evaluate all finished SSL + Liver-ROI models, LOCO OOD, Super-Ensembles, & 80-case CC reranker!
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
export REPO_ROOT
export TRIALS_BN_ROOT="${TRIALS_BN_ROOT:-/mnt/bn/videocut-dreamina/lrz}"
export TRIALS_WORK_DIR="${TRIALS_WORK_DIR:-/mnt/bn/videocut-dreamina/lrz/ELEC5690-Project/work}"
export nnUNet_raw="$TRIALS_WORK_DIR/nnUNet_raw"
export nnUNet_preprocessed="$TRIALS_WORK_DIR/nnUNet_preprocessed"
export nnssl_pretrained_models="$TRIALS_BN_ROOT/pretrained_models"
export HF_HOME="$TRIALS_BN_ROOT/.cache/hf"
export MPLCONFIGDIR="/tmp/matplotlib"
export PYTHONPATH="$REPO_ROOT/src:${PYTHONPATH:-}"
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export nnUNet_n_proc_DA=6
export nnUNet_compile=false

EVAL_PY="/opt/trials_venv/bin/python"
BASE_BIN="/opt/trials_venv/bin"
SSL_VENV="$TRIALS_BN_ROOT/venvs/nnunet_ssl_py311"
SSL_PY="$SSL_VENV/bin/python"
SSL_BIN="$SSL_VENV/bin"

SPLITS="$REPO_ROOT/artifacts/splits_5fold.json"
SPLITS_LOCO="$REPO_ROOT/artifacts/splits_loco_egypt2china.json"
GT501="$nnUNet_raw/Dataset501_TriALS_Venous/labelsTr"
LIVER_DIR="$TRIALS_WORK_DIR/liver_masks_fast"
RES_A="$TRIALS_WORK_DIR/nnUNet_results"
RES_SSL="$TRIALS_WORK_DIR/nnUNet_results_ssl"
TB_EVAL="$TRIALS_WORK_DIR/eval_trackb"
LOG_DIR="$TRIALS_WORK_DIR/logs"
mkdir -p "$MPLCONFIGDIR" "$TB_EVAL" "$LOG_DIR"

echo "========== [STEP 0] Purging Disallowed Dataset506 (4-Phase) & Running Venous-Only Audit =========="
rm -rf \
  "$nnUNet_raw/Dataset506_TriALS_4Phase_Raw" \
  "$nnUNet_preprocessed/Dataset506_TriALS_4Phase_Raw" \
  "$RES_A/Dataset506_TriALS_4Phase_Raw" \
  "$RES_SSL/Dataset506_TriALS_4Phase_Raw" \
  "$TB_EVAL"/DS506_* \
  "$TB_EVAL"/*506* \
  "$TRIALS_WORK_DIR/eval_ssl"/*506* \
  "$TRIALS_WORK_DIR/eval_superens"/*506* 2>/dev/null || true

"$EVAL_PY" - <<'PY'
import os, json
from pathlib import Path

raw = Path(os.environ["nnUNet_raw"])
bad = []
for ds in sorted(raw.glob("Dataset*")):
    imgs = sorted((ds / "imagesTr").glob("*.nii.gz")) if (ds / "imagesTr").exists() else []
    lbls = sorted((ds / "labelsTr").glob("*.nii.gz")) if (ds / "labelsTr").exists() else []
    # Check symlink targets and filenames for any non-venous CT phase!
    non_venous = []
    for p in imgs + lbls:
        s = f"{p.name} -> {os.path.realpath(p)}".lower()
        if any(k in s for k in ("arterial", "delayed", "nocontrast", "noncontrast", "4phase")):
            non_venous.append(p.name)
    dj = json.loads((ds / "dataset.json").read_text()) if (ds / "dataset.json").exists() else {}
    n_ch = len(dj.get("channel_names", {}))
    print(f"  [AUDIT] {ds.name}: labels={len(lbls)}, images={len(imgs)} (ch={n_ch}), non_venous={len(non_venous)}")
    if non_venous or len(lbls) != 80:
        bad.append((ds.name, len(lbls), non_venous[:5]))
if bad:
    raise RuntimeError(f"VENOUS-ONLY AUDIT FAILED: {bad}")
print("  [AUDIT OK] 100% of datasets on ByteNAS are strictly 80 portal-venous scans!")
PY

echo "========== [STEP 1] GPU-FIRST Mode: Deferring CPU-only eval/ensemble to spare cores AFTER GPUs hit 100%! =========="
eval_tb_fold0() {
  local tag="$1" vdir="$2"
  [[ -f "$vdir/summary.json" ]] || return 0
  local ob="$TB_EVAL/${tag}_fold0"
  if [[ ! -f "$ob/official/metrics.csv" ]]; then
    echo "[TB Eval] Official 6-metric eval: $tag"
    "$EVAL_PY" -m trials_g02.eval.official_eval --splits-json "$SPLITS" --fold 0 \
      --pred-dir "$vdir" --gt-dir "$GT501" --metrics-dir "$ob/official" || true
    "$EVAL_PY" -m trials_g02.eval.diagnostics --splits-json "$SPLITS" --fold 0 \
      --pred-dir "$vdir" --gt-dir "$GT501" --out-dir "$ob/diagnostics" || true
  fi
  for preset in v2 v3; do
    if ls "$vdir"/*.npz >/dev/null 2>&1 && [[ ! -f "$ob/calibrated_${preset}/nested_oof_official_metrics/metrics.csv" ]]; then
      echo "[TB Calibrate $preset] $tag"
      "$EVAL_PY" -m trials_g02.postprocess.calibrate --splits "$SPLITS" --fold 0 --inner-k 4 \
        --grid-preset "$preset" --workers 8 --prob-dir "$vdir" --gt-dir "$GT501" \
        --out-dir "$ob/calibrated_${preset}" || true
      "$EVAL_PY" -m trials_g02.eval.diagnostics --splits-json "$SPLITS" --fold 0 \
        --pred-dir "$ob/calibrated_${preset}/nested_oof_predictions" --gt-dir "$GT501" \
        --out-dir "$ob/diagnostics_${preset}" || true
    fi
  done
  if ls "$vdir"/*.npz >/dev/null 2>&1 && [[ ! -f "$ob/fp_analysis.json" ]]; then
    "$EVAL_PY" "$REPO_ROOT/scripts/analyze_fps.py" --splits-json "$SPLITS" --fold 0 \
      --prob-dir "$vdir" --gt-dir "$GT501" --out "$ob/fp_analysis.json" || true
  fi
  if (( $(ls -1 "$LIVER_DIR"/TriALS-*.nii.gz 2>/dev/null | wc -l || true) >= 80 )); then
    if [[ -d "$ob/calibrated_v3/nested_oof_predictions" && ! -f "$ob/gate10_v3/official/metrics.csv" ]]; then
      "$EVAL_PY" "$REPO_ROOT/scripts/eval_liver_gate.py" --mode gate --splits-json "$SPLITS" --fold 0 \
        --gt-dir "$GT501" --liver-dir "$LIVER_DIR" --pred-dir "$ob/calibrated_v3/nested_oof_predictions" \
        --dilate-mm 10.0 --out-dir "$ob/gate10_v3" || true
    fi
    if [[ ! -f "$ob/gate10_raw/official/metrics.csv" ]]; then
      "$EVAL_PY" "$REPO_ROOT/scripts/eval_liver_gate.py" --mode gate --splits-json "$SPLITS" --fold 0 \
        --gt-dir "$GT501" --liver-dir "$LIVER_DIR" --pred-dir "$vdir" \
        --dilate-mm 10.0 --out-dir "$ob/gate10_raw" || true
    fi
  fi
}

echo "  (503 & 504 ResEnc-L already uncropped & calibrated; CPU watcher launches alongside 4xB40 below!)"

echo "========== [STEP 2] Registering Wave 5 Non-Conflicting PretrainedTrainer Subclasses =========="
"$SSL_PY" - <<'PY'
from pathlib import Path
from os.path import join
import nnunetv2
from nnunetv2.utilities.find_class_by_name import recursive_find_python_class

base_dir = join(nnunetv2.__path__[0], "training", "nnUNetTrainer")
dst = Path(base_dir) / "variants" / "trials_g02" / "PretrainedTrainer_TriALS_W5.py"
dst.parent.mkdir(parents=True, exist_ok=True)
code = '''"""Wave 5 venous-only PretrainedTrainer variants (isolated file; never overwrites Job #8!)."""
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


def _wrap_ds(trainer, base_loss):
    if trainer.enable_deep_supervision:
        ds_scales = trainer._get_deep_supervision_scales()
        weights = np.array([1.0 / (2 ** i) for i in range(len(ds_scales))], dtype=np.float64)
        if len(weights) > 1:
            weights[-1] = 0.0
        weights = weights / weights.sum()
        return DeepSupervisionWrapper(base_loss, weights)
    return base_loss


if _PT is not None:
    class PretrainedTrainer_TriALS_Blob050_250ep(_PT):
        def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict, device: torch.device = torch.device("cuda")):
            super().__init__(plans, configuration, fold, dataset_json, device=device)
            self.num_epochs = 250

        def _build_loss(self):
            return _wrap_ds(self, BlobDiceCELoss(
                blob_weight=0.50, weight_ce=1.0, weight_dice=1.0, blob_bce_weight=0.5,
                roi_margin=6, ignore_label=self.label_manager.ignore_label, additive_blob=False,
            ))

    class PretrainedTrainer_TriALS_Blob025_TopK10_250ep(_PT):
        def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict, device: torch.device = torch.device("cuda")):
            super().__init__(plans, configuration, fold, dataset_json, device=device)
            self.num_epochs = 250

        def _build_loss(self):
            return _wrap_ds(self, BlobDiceCELoss(
                blob_weight=0.25, weight_ce=1.0, weight_dice=1.0, blob_bce_weight=0.5,
                roi_margin=6, ignore_label=self.label_manager.ignore_label, additive_blob=False,
                topk_ce_percent=10.0,
            ))
'''
dst.write_text(code, encoding="utf-8")
for cname in (
    "PretrainedTrainer_TriALS_Blob025_250ep",
    "PretrainedTrainer_TriALS_Blob050_250ep",
    "PretrainedTrainer_TriALS_Blob025_TopK10_250ep",
):
    c = recursive_find_python_class(base_dir, cname, current_module="nnunetv2.training.nnUNetTrainer")
    assert c is not None, f"Failed to resolve {cname}"
    print(f"  [OK] Registered {cname} -> {c}")
PY

# Ensure standard 2.8.1 trainers are registered inside /opt/trials_venv (no-op if baked/present)
"$EVAL_PY" "$REPO_ROOT/scripts/register_trainers.py" || true

echo "========== [STEP 3] Creating Zero-Copy Symlinked Dataset509 (Venous LOCO: Egypt 60 -> China 20) =========="
CNN_505_PLANS="$(ls -1 "$nnUNet_preprocessed/Dataset505_TriALS_Venous_SSL"/ptPlans*nnFoundationCNN*.json | head -n 1 | xargs basename | sed 's/\.json$//')"
CNN_507_PLANS="$(ls -1 "$nnUNet_preprocessed/Dataset507_TriALS_LiverRaw_SSL"/ptPlans*nnFoundationCNN*.json | head -n 1 | xargs basename | sed 's/\.json$//')"
echo "  CNN_505_PLANS=$CNN_505_PLANS"
echo "  CNN_507_PLANS=$CNN_507_PLANS"

DS509_RAW="$nnUNet_raw/Dataset509_TriALS_LiverRaw_LOCO_SSL"
DS509_PRE="$nnUNet_preprocessed/Dataset509_TriALS_LiverRaw_LOCO_SSL"
SRC507_RAW="$nnUNet_raw/Dataset507_TriALS_LiverRaw_SSL"
SRC507_PRE="$nnUNet_preprocessed/Dataset507_TriALS_LiverRaw_SSL"

if [[ ! -f "$DS509_RAW/dataset.json" ]]; then
  mkdir -p "$DS509_RAW"
  ln -sfn "$SRC507_RAW/imagesTr" "$DS509_RAW/imagesTr"
  ln -sfn "$SRC507_RAW/labelsTr" "$DS509_RAW/labelsTr"
  cp -f "$SRC507_RAW/dataset.json" "$DS509_RAW/dataset.json"
  cp -f "$SRC507_RAW/liver_bboxes.json" "$DS509_RAW/liver_bboxes.json"
fi

if [[ ! -f "$DS509_PRE/${CNN_507_PLANS}.json" ]]; then
  mkdir -p "$DS509_PRE"
  for item in "$SRC507_PRE"/*; do
    bn="$(basename "$item")"
    case "$bn" in
      splits_final.json|ptPlans*nnFoundationCNN*.json|nnUNetPlans.json) continue ;;
      *) ln -sfn "$item" "$DS509_PRE/$bn" ;;
    esac
  done
  "$EVAL_PY" - "$SRC507_PRE" "$DS509_PRE" "$CNN_507_PLANS" <<'PY'
import json, sys
from pathlib import Path
src, dst, pname = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
for fn in (f"{pname}.json", "nnUNetPlans.json"):
    if (src / fn).exists():
        d = json.loads((src / fn).read_text())
        d["dataset_name"] = "Dataset509_TriALS_LiverRaw_LOCO_SSL"
        (dst / fn).write_text(json.dumps(d, indent=2))
PY
fi
cp -f "$SPLITS_LOCO" "$DS509_PRE/splits_final.json"
echo "  [OK] Prepared zero-copy LOCO Dataset509 (train=60 Egypt venous, val=20 China venous)."

echo "========== [STEP 4] Launching 4xB40 Venous-Only Pretrained + Liver-ROI Suite =========="
ts="$(date -u '+%Y%m%d_%H%M%S')"

run_ssl_retry() {
  local ds="$1" plans="$2" tr="$3" fold="$4" gpu="$5" stag="$6"
  export CUDA_VISIBLE_DEVICES="$gpu"
  export nnUNet_results="$RES_SSL"
  local ds_name
  ds_name="$(basename "$(ls -d "$nnUNet_preprocessed/Dataset${ds}_"* | head -n 1)")"
  local fdir="$RES_SSL/$ds_name/${tr}__${plans}__3d_fullres/fold_${fold}"
  if [[ -f "$fdir/validation/summary.json" ]]; then
    echo "[SKIP] $ds_name $tr fold_$fold already validated."
    return 0
  fi
  sleep "$stag"
  local extra=()
  [[ -f "$fdir/checkpoint_latest.pth" ]] && extra+=(--c)
  echo "[LAUNCH GPU $gpu] nnUNetv2_train_pretrained $ds 3d_fullres $fold -p $plans -tr $tr --npz ${extra[*]:-}"
  if ! "$SSL_BIN/nnUNetv2_train_pretrained" "$ds" 3d_fullres "$fold" -p "$plans" -tr "$tr" --npz "${extra[@]}"; then
    echo "[RETRY GPU $gpu] Attempt 1 failed; sleeping 20s and retrying..."
    sleep 20
    if [[ -f "$fdir/checkpoint_final.pth" ]]; then
      "$SSL_BIN/nnUNetv2_train_pretrained" "$ds" 3d_fullres "$fold" -p "$plans" -tr "$tr" --val --npz
    elif [[ -f "$fdir/checkpoint_latest.pth" ]]; then
      "$SSL_BIN/nnUNetv2_train_pretrained" "$ds" 3d_fullres "$fold" -p "$plans" -tr "$tr" --c --npz
    else
      "$SSL_BIN/nnUNetv2_train_pretrained" "$ds" 3d_fullres "$fold" -p "$plans" -tr "$tr" --npz
    fi
  fi
}

run_slot3() {
  export CUDA_VISIBLE_DEVICES=3
  sleep 18
  # 3A) Resume venous-only Dataset503 ResEnc-M LiverSDM (~1.8h remaining!)
  export nnUNet_results="$RES_A"
  local f503m="$RES_A/Dataset503_TriALS_Venous_MW_LiverSDM/nnUNetTrainer_TriALS_InstVolBlob_250ep__nnUNetResEncUNetMPlans__3d_fullres/fold_0"
  if [[ ! -f "$f503m/validation/summary.json" ]]; then
    local ex=()
    [[ -f "$f503m/checkpoint_latest.pth" ]] && ex+=(--c)
    echo "[LAUNCH GPU 3A] Dataset503 ResEnc-M LiverSDM (${ex[*]:-fresh})"
    "$BASE_BIN/nnUNetv2_train" 503 3d_fullres 0 -tr nnUNetTrainer_TriALS_InstVolBlob_250ep -p nnUNetResEncUNetMPlans --npz "${ex[@]}" \
      || { sleep 15; "$BASE_BIN/nnUNetv2_train" 503 3d_fullres 0 -tr nnUNetTrainer_TriALS_InstVolBlob_250ep -p nnUNetResEncUNetMPlans --c --npz || true; }
  fi
  # 3B) Cross-center LOCO OOD (Egypt 60 -> China 20, strictly venous-only!) for nnFoundationCNN + Blob025
  run_ssl_retry 509 "$CNN_507_PLANS" PretrainedTrainer_TriALS_Blob025_250ep 0 3 0
}

LOGS=(
  "$LOG_DIR/w5_slot0_505_blob025_${ts}.log"
  "$LOG_DIR/w5_slot1_507_blob050_${ts}.log"
  "$LOG_DIR/w5_slot2_507_blob025_topk10_${ts}.log"
  "$LOG_DIR/w5_slot3_503m_then_loco509_${ts}.log"
)
PIDS=()
run_ssl_retry 505 "$CNN_505_PLANS" PretrainedTrainer_TriALS_Blob025_250ep        0 0 0  >"${LOGS[0]}" 2>&1 & PIDS+=("$!")
run_ssl_retry 507 "$CNN_507_PLANS" PretrainedTrainer_TriALS_Blob050_250ep        0 1 6  >"${LOGS[1]}" 2>&1 & PIDS+=("$!")
run_ssl_retry 507 "$CNN_507_PLANS" PretrainedTrainer_TriALS_Blob025_TopK10_250ep 0 2 12 >"${LOGS[2]}" 2>&1 & PIDS+=("$!")
run_slot3                                                                               >"${LOGS[3]}" 2>&1 & PIDS+=("$!")

for i in 0 1 2 3; do
  echo "  -> GPU $i | pid=${PIDS[$i]} | ${LOGS[$i]}"
done

# Background CPU auto-evaluator: uses spare cores (120 CPUs total!) while all 4xB40 GPUs run at 100%!
# Triggers once at t=45s (503+504+W4 ensembles & M3 80-case CC reranker), and automatically re-triggers
# whenever Job #8 or Job #10 writes a NEW `fold_0/validation/summary.json` (e.g. nnFoundationCNN @ ~17:52)!
CPU_EVAL_LOG="$LOG_DIR/w5_bg_cpueval_${ts}.log"
CPU_EVAL_PID=""
LAST_SJ_SIG=""
PRINTED_PASS=0

maybe_launch_bg_cpueval() {
  if [[ -n "$CPU_EVAL_PID" ]] && kill -0 "$CPU_EVAL_PID" 2>/dev/null; then
    return 0
  fi
  if [[ -n "$CPU_EVAL_PID" && "$PRINTED_PASS" -eq 0 ]]; then
    PRINTED_PASS=1
    echo ">>> [BG-CPU-EVAL PASS FINISHED] Top 30 rows of SUPERENS_SUMMARY.md:"
    head -n 36 "$TRIALS_WORK_DIR/SUPERENS_SUMMARY.md" 2>/dev/null || true
    for rj in "$TRIALS_WORK_DIR"/eval/*/cc_reranker_80oof/reranker_summary.json; do
      [[ -f "$rj" ]] && { echo ">>> [CC-RERANKER] $rj:"; cat "$rj"; }
    done
  fi
  local cur_sig
  cur_sig="$(find "$RES_SSL" "$RES_A/Dataset503_TriALS_Venous_MW_LiverSDM" "$RES_A/Dataset504_TriALS_Venous_Raw_LiverCrop" -name summary.json 2>/dev/null | sort | tr '\n' '|' || true)"
  if [[ -z "$LAST_SJ_SIG" || "$cur_sig" != "$LAST_SJ_SIG" ]]; then
    LAST_SJ_SIG="$cur_sig"
    PRINTED_PASS=0
    (
      sleep 30
      # Ensure 503M / any new 503/504 validations are uncropped too
      for ds_id in 503 504; do
        ds_dir="$(ls -d "$nnUNet_raw/Dataset${ds_id}_"* 2>/dev/null | head -n 1 || true)"
        [[ -n "$ds_dir" && -f "$ds_dir/liver_bboxes.json" ]] || continue
        ds_base="$(basename "$ds_dir")"
        for sj in "$RES_A/$ds_base"/*/fold_0/validation/summary.json; do
          [[ -f "$sj" ]] || continue
          vdir="$(dirname "$sj")"
          ctag="$(basename "$(dirname "$(dirname "$vdir")")")"
          unc="$TB_EVAL/uncropped/DS${ds_id}__${ctag}"
          [[ -f "$unc/summary.json" ]] || nice -n 10 "$EVAL_PY" "$REPO_ROOT/scripts/uncrop_predictions.py" \
            --src-dir "$vdir" --bbox-json "$ds_dir/liver_bboxes.json" --native-gt-dir "$GT501" --out-dir "$unc" || true
          eval_tb_fold0 "UNCROP_${ds_id}_${ctag}" "$unc" || true
        done
      done
      EVAL_WORKERS=8 nice -n 10 bash "$REPO_ROOT/scripts/eval_ssl_and_superens.sh" || true
    ) >>"$CPU_EVAL_LOG" 2>&1 &
    CPU_EVAL_PID="$!"
    echo "  [bg-cpu-eval] Started pass (pid=$CPU_EVAL_PID, log=$CPU_EVAL_LOG)"
  fi
}

while true; do
  alive=0
  for pid in "${PIDS[@]}"; do kill -0 "$pid" 2>/dev/null && alive=$((alive + 1)); done
  echo "--- [HEARTBEAT $(date -u '+%H:%M:%S UTC') | wave5_venous_ssl | alive=$alive/4] ---"
  nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.total,temperature.gpu --format=csv,noheader 2>/dev/null || true
  for i in 0 1 2 3; do
    st="DONE"; kill -0 "${PIDS[$i]}" 2>/dev/null && st="RUN "
    ll="$(grep -E "Epoch |Pseudo dice|Yayy|LAUNCH|RETRY|ERROR|Traceback|Exception" "${LOGS[$i]}" 2>/dev/null | tail -n 2 | tr '\n' ' ' | cut -c1-220 || true)"
    [[ -z "$ll" ]] && ll="$(tail -n 1 "${LOGS[$i]}" 2>/dev/null | cut -c1-220 || true)"
    echo "  [slot $i $st] $ll"
  done
  maybe_launch_bg_cpueval
  if [[ -n "$CPU_EVAL_PID" ]] && kill -0 "$CPU_EVAL_PID" 2>/dev/null; then
    cl="$(tail -n 1 "$CPU_EVAL_LOG" 2>/dev/null | cut -c1-180 || true)"
    echo "  [bg-cpu RUN ] $cl"
  fi
  (( alive == 0 )) && break
  sleep 120
done
[[ -n "$CPU_EVAL_PID" ]] && wait "$CPU_EVAL_PID" || true

for i in 0 1 2 3; do
  if ! wait "${PIDS[$i]}"; then
    echo "!!! [W5] slot $i FAILED! Tail of ${LOGS[$i]}:"
    tail -n 60 "${LOGS[$i]}" || true
  else
    echo "+++ [W5] slot $i SUCCEEDED (${LOGS[$i]})"
  fi
done

echo "========== [STEP 5] Evaluating ALL Finished Venous SSL + 503M + LOCO509 + Super-Ensembles =========="
# Uncrop Dataset503 ResEnc-M if finished
sj503m="$RES_A/Dataset503_TriALS_Venous_MW_LiverSDM/nnUNetTrainer_TriALS_InstVolBlob_250ep__nnUNetResEncUNetMPlans__3d_fullres/fold_0/validation/summary.json"
if [[ -f "$sj503m" ]]; then
  unc503m="$TB_EVAL/uncropped/DS503__nnUNetTrainer_TriALS_InstVolBlob_250ep__nnUNetResEncUNetMPlans__3d_fullres"
  [[ -f "$unc503m/summary.json" ]] || "$EVAL_PY" "$REPO_ROOT/scripts/uncrop_predictions.py" \
    --src-dir "$(dirname "$sj503m")" \
    --bbox-json "$nnUNet_raw/Dataset503_TriALS_Venous_MW_LiverSDM/liver_bboxes.json" \
    --native-gt-dir "$GT501" --out-dir "$unc503m"
  eval_tb_fold0 "UNCROP_503_nnUNetTrainer_TriALS_InstVolBlob_250ep__nnUNetResEncUNetMPlans__3d_fullres" "$unc503m"
fi

# Uncrop & evaluate LOCO OOD Dataset509 (Egypt 60 -> China 20, strictly venous!)
sj509="$(ls "$RES_SSL"/Dataset509_TriALS_LiverRaw_LOCO_SSL/*/fold_0/validation/summary.json 2>/dev/null | head -n 1 || true)"
if [[ -n "$sj509" ]]; then
  unc509="$TRIALS_WORK_DIR/eval_loco/SSL509_CNN_Blob025_uncropped"
  [[ -f "$unc509/summary.json" ]] || "$EVAL_PY" "$REPO_ROOT/scripts/uncrop_predictions.py" \
    --src-dir "$(dirname "$sj509")" --bbox-json "$DS509_RAW/liver_bboxes.json" \
    --native-gt-dir "$GT501" --out-dir "$unc509"
  ob509="$TRIALS_WORK_DIR/eval_loco/SSL509_CNN_Blob025"
  "$EVAL_PY" -m trials_g02.eval.official_eval --splits-json "$SPLITS_LOCO" --fold 0 \
    --pred-dir "$unc509" --gt-dir "$GT501" --metrics-dir "$ob509/official" || true
  "$EVAL_PY" -m trials_g02.eval.diagnostics --splits-json "$SPLITS_LOCO" --fold 0 \
    --pred-dir "$unc509" --gt-dir "$GT501" --out-dir "$ob509/diagnostics" || true
  "$EVAL_PY" "$REPO_ROOT/scripts/eval_liver_gate.py" --mode gate --splits-json "$SPLITS_LOCO" --fold 0 \
    --gt-dir "$GT501" --liver-dir "$LIVER_DIR" --pred-dir "$unc509" \
    --dilate-mm 10.0 --out-dir "$ob509/gate10_raw" || true
  echo "[LOCO 509 SSL] Zero-shot Egypt->China raw metrics:"
  cat "$ob509/official/metrics.csv" || true
fi

# Full SSL + Super-Ensemble + 80-case CC reranker sweep
bash "$REPO_ROOT/scripts/eval_ssl_and_superens.sh" || true

echo "========== [WAVE 5 VENOUS SSL COMPLETE] $(date -u '+%Y-%m-%d %H:%M:%S UTC') =========="
