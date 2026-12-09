#!/usr/bin/env bash
# Wave 6 Flexible Multi-Slot GPU-First Track-B 5-Fold CV Runner (100% Venous-Only).
#
# Launches 1..4 matched-duration training slots simultaneously (1 GPU per slot, 98-100%
# GPU util, zero straggler waste!) while a background spare-CPU watcher runs
# `eval_ssl_and_superens.sh` and `eval_80case_superens.sh` whenever any new
# `validation/summary.json` lands across ByteNAS!
#
# Usage:
#   SLOTS="ssl:507:nnFoundationCNN:PretrainedTrainer_TriALS_Blob025_250ep:4 \
#          ssl:505:nnFoundationCNN:PretrainedTrainer_TriALS_Blob025_250ep:1 \
#          ssl:505:nnFoundationCNN:PretrainedTrainer_TriALS_Blob025_250ep:2 \
#          ssl:505:nnFoundationCNN:PretrainedTrainer_TriALS_Blob025_250ep:3" \
#   bash scripts/run_wave6_trackb_cv5.sh
#
# Slot format: BACKEND:DS_ID:PLANS_GREP:TRAINER:FOLD
#   - BACKEND=ssl  -> nnunet_ssl_py311 (nnUNetv2 2.9.0, nnUNet_results_ssl)
#   - BACKEND=base -> /opt/trials_venv (nnUNetv2 2.8.1, nnUNet_results)
set -euo pipefail

if [[ -z "${SLOTS:-}" ]]; then
  echo "ERROR: Please set SLOTS env var (space-separated BACKEND:DS_ID:PLANS_GREP:TRAINER:FOLD)" >&2
  exit 2
fi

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
export nnUNet_n_proc_DA="${nnUNet_n_proc_DA:-6}"
export nnUNet_compile=false
mkdir -p "$MPLCONFIGDIR" "$TRIALS_WORK_DIR/logs"

SSL_VENV="$TRIALS_BN_ROOT/venvs/nnunet_ssl_py311"
SSL_BIN="$SSL_VENV/bin"
BASE_BIN="/opt/trials_venv/bin"
EVAL_PY="$BASE_BIN/python"
[[ -x "$EVAL_PY" ]] || EVAL_PY="$SSL_BIN/python"
RES_A="$TRIALS_WORK_DIR/nnUNet_results"
RES_SSL="$TRIALS_WORK_DIR/nnUNet_results_ssl"
SPLITS="$REPO_ROOT/artifacts/splits_5fold.json"
LOG_DIR="$TRIALS_WORK_DIR/logs"
TAG="${WAVE_TAG:-wave6_trackb_cv5}"

echo "========== [WAVE 6 TRACK-B CV5 | $TAG] $(date -u '+%Y-%m-%d %H:%M:%S UTC') =========="
echo "  REPO_ROOT=$REPO_ROOT"
echo "  SLOTS=$SLOTS"

# 1. Register standard + Wave 5 SSL trainers idempotently
"$EVAL_PY" "$REPO_ROOT/scripts/register_trainers.py" || true
"$SSL_BIN/python" "$REPO_ROOT/scripts/register_trainers.py" || true
"$SSL_BIN/python" - <<'PY'
from os.path import join
from pathlib import Path
import nnunetv2
from nnunetv2.utilities.find_class_by_name import recursive_find_python_class

base_dir = join(nnunetv2.__path__[0], "training", "nnUNetTrainer")
dst = Path(base_dir) / "variants" / "trials_g02" / "PretrainedTrainer_TriALS_Wave5.py"
dst.parent.mkdir(parents=True, exist_ok=True)
(dst.parent / "__init__.py").touch(exist_ok=True)
code = '''from os.path import join
import numpy as np
import torch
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
    print(f"  [OK] Registered {cname}")
PY

# 2. Launch GPU slots immediately (GPU-First!)
run_slot() {
  local spec="$1" gpu="$2" stag="$3"
  IFS=':' read -r backend ds_id plans_grep trainer fold <<< "$spec"
  local ds_pre ds_name plans fdir cmd_bin
  ds_pre="$(ls -d "$nnUNet_preprocessed/Dataset${ds_id}_"* | head -n 1)"
  ds_name="$(basename "$ds_pre")"
  cp -f "$SPLITS" "$ds_pre/splits_final.json"

  export CUDA_VISIBLE_DEVICES="$gpu"
  if [[ "$backend" == "ssl" ]]; then
    export nnUNet_results="$RES_SSL"
    plans="$(ls -1 "$ds_pre"/ptPlans*"$plans_grep"*.json | head -n 1 | xargs basename | sed 's/\.json$//')"
    cmd_bin="$SSL_BIN/nnUNetv2_train_pretrained"
  elif [[ "$backend" == "base" ]]; then
    export nnUNet_results="$RES_A"
    plans="$plans_grep"
    cmd_bin="$BASE_BIN/nnUNetv2_train"
  else
    echo "ERROR: unknown backend '$backend' in spec '$spec'" >&2
    return 2
  fi

  fdir="$nnUNet_results/$ds_name/${trainer}__${plans}__3d_fullres/fold_${fold}"
  if [[ -f "$fdir/validation/summary.json" ]] && (( $(ls -1 "$fdir/validation"/*.npz 2>/dev/null | wc -l || true) >= 16 )); then
    echo "[SKIP GPU $gpu] $ds_name $trainer fold_$fold already validated with .npz."
    return 0
  fi

  sleep "$stag"
  local extra=()
  [[ -f "$fdir/checkpoint_latest.pth" ]] && extra+=(--c)
  echo "[LAUNCH GPU $gpu] $cmd_bin $ds_id 3d_fullres $fold -p $plans -tr $trainer --npz ${extra[*]:-}"
  if ! "$cmd_bin" "$ds_id" 3d_fullres "$fold" -p "$plans" -tr "$trainer" --npz "${extra[@]}"; then
    echo "[RETRY GPU $gpu] Attempt 1 failed; sleeping 20s and retrying..."
    sleep 20
    if [[ -f "$fdir/checkpoint_final.pth" ]]; then
      "$cmd_bin" "$ds_id" 3d_fullres "$fold" -p "$plans" -tr "$trainer" --val --npz
    elif [[ -f "$fdir/checkpoint_latest.pth" ]]; then
      "$cmd_bin" "$ds_id" 3d_fullres "$fold" -p "$plans" -tr "$trainer" --c --npz
    else
      "$cmd_bin" "$ds_id" 3d_fullres "$fold" -p "$plans" -tr "$trainer" --npz
    fi
  fi
}

ts="$(date -u '+%Y%m%d_%H%M%S')"
read -r -a SLOT_ARR <<< "$SLOTS"
NSLOTS="${#SLOT_ARR[@]}"
PIDS=()
LOGS=()

for idx in "${!SLOT_ARR[@]}"; do
  spec="${SLOT_ARR[$idx]}"
  safe="${spec//:/_}"
  lf="$LOG_DIR/${TAG}_slot${idx}_g${idx}_${safe}_${ts}.log"
  LOGS+=("$lf")
  run_slot "$spec" "$idx" $(( idx * 6 )) >"$lf" 2>&1 &
  PIDS+=("$!")
  echo "  -> slot $idx | GPU $idx | pid=${PIDS[$idx]} | $spec | log=$lf"
done

# Immediately publish any already-completed Fold-0 SUPERENS + 80-case OOF tables while GPUs warm up (~5s)!
"$EVAL_PY" - <<'PY' || true
import os
from pathlib import Path
from trials_g02.eval.official_eval import compute_course_ranks, parse_official_metrics_csv

work = Path(os.environ["TRIALS_WORK_DIR"])
cols = [
    ("lesion_dice_per_case", "Dice/c"),
    ("lesion_dice", "LesDice"),
    ("lesion_precision", "Prec>.5"),
    ("lesion_precision_greater_zero", "Prec>0"),
    ("lesion_recall", "Rec>.5"),
    ("lesion_recall_greater_zero", "Rec>0"),
]

# 1) Fold-0 Track-B + SSL + Super-Ensemble Summary
methods = {}
for base_name in ("eval_ssl", "eval_superens", "eval_trackb"):
    bd = work / base_name
    if bd.exists():
        for mcsv in sorted(bd.rglob("metrics.csv")):
            label = f"{base_name}/" + "/".join(mcsv.relative_to(bd).parts[:-1])
            try:
                methods[label] = parse_official_metrics_csv(mcsv)
            except Exception:
                pass
for k, rel in (
    ("[TrackA] B0_raw", "eval_ablation/B0_fold0/official/metrics.csv"),
    ("[TrackA] B1_raw", "eval_ablation/B1_fold0/official/metrics.csv"),
    ("[TrackA] M5L_raw_b025_v2", "eval_ablation/M5_ResEncL_raw_b025_fold0/hysteresis_v2_innercv/nested_oof_official_metrics/metrics.csv"),
    ("[TrackA] M5L_b05_v2", "eval_ablation/M5_ResEncL_b05_fold0/hysteresis_v2_innercv/nested_oof_official_metrics/metrics.csv"),
    ("[TrackA] ENS_5m_v3 (#1)", "eval_ablation/ENS_M5Lraw_M5Lrawb025_M5Lb05_B2L_M3_fold0/calibrated_v3/nested_oof_official_metrics/metrics.csv"),
):
    p = work / rel
    if p.exists():
        methods[k] = parse_official_metrics_csv(p)
if methods:
    ranked = compute_course_ranks(methods)
    lines = [
        f">>> [INSTANT SNAPSHOT] Track-B SSL + Super-Ensemble Top 40 ({len(ranked)} Fold-0 Runs)",
        "| # | Run | " + " | ".join(h for _, h in cols) + " | Mean6 | MeanRank |",
        "| ---: | :--- | " + " | ".join("---:" for _ in cols) + " | ---: | ---: |",
    ]
    for i, (name, vals) in enumerate(ranked.items(), start=1):
        m6 = sum(vals[k] for k, _ in cols) / 6.0
        lines.append(f"| {i} | `{name}` | " + " | ".join(f"{vals[k]:.4f}" for k, _ in cols) + f" | {m6:.4f} | {vals['mean_rank']:.3f} |")
    full_txt = "\n".join(lines) + "\n"
    (work / "SUPERENS_SUMMARY.md").write_text(full_txt, encoding="utf-8")
    print("\n".join(lines[:43]))

# 2) Current 80-Case 5-Fold OOF Summary
eval_root = work / "eval"
m80 = {}
if eval_root.exists():
    for mcsv in sorted(eval_root.rglob("metrics.csv")):
        pcsv = mcsv.parent / "per_case_metrics.csv"
        if pcsv.exists() and sum(1 for _ in pcsv.open("r", encoding="utf-8")) < 80:
            continue
        rel = "/".join(mcsv.relative_to(eval_root).parts[:-1])
        try:
            m80[rel] = parse_official_metrics_csv(mcsv)
        except Exception:
            pass
if m80:
    ranked80 = compute_course_ranks(m80)
    lines80 = [
        f">>> [INSTANT SNAPSHOT] Full 80-Case 5-Fold OOF ({len(ranked80)} Runs)",
        "| # | Run | " + " | ".join(h for _, h in cols) + " | Mean6 | MeanRank |",
        "| ---: | :--- | " + " | ".join("---:" for _ in cols) + " | ---: | ---: |",
    ]
    for i, (name, vals) in enumerate(ranked80.items(), start=1):
        m6 = sum(vals[k] for k, _ in cols) / 6.0
        lines80.append(f"| {i} | `{name}` | " + " | ".join(f"{vals[k]:.4f}" for k, _ in cols) + f" | {m6:.4f} | {vals['mean_rank']:.3f} |")
    full80 = "\n".join(lines80) + "\n"
    (work / "OOF80_GRAND_SUMMARY.md").write_text(full80, encoding="utf-8")
    print("\n".join(lines80[:48]))
PY

# 3. Background spare-CPU watcher (Fold-0 SSL + 80-Case Grand OOF!)
CPU_EVAL_LOG="$LOG_DIR/${TAG}_bg_cpueval_${ts}.log"
CPU_EVAL_PID=""
LAST_SIG=""
PRINTED_PASS=0
ENABLE_BG_EVAL="${ENABLE_BG_EVAL:-1}"

maybe_launch_bg_cpueval() {
  (( ENABLE_BG_EVAL == 1 )) || return 0
  if [[ -n "$CPU_EVAL_PID" ]] && kill -0 "$CPU_EVAL_PID" 2>/dev/null; then
    return 0
  fi
  if [[ -n "$CPU_EVAL_PID" && "$PRINTED_PASS" -eq 0 ]]; then
    PRINTED_PASS=1
    echo ">>> [BG-CPU-EVAL PASS FINISHED] Top 30 rows of SUPERENS_SUMMARY.md:"
    head -n 36 "$TRIALS_WORK_DIR/SUPERENS_SUMMARY.md" 2>/dev/null || true
    if [[ -f "$TRIALS_WORK_DIR/OOF80_GRAND_SUMMARY.md" ]]; then
      echo ">>> [BG-CPU-EVAL PASS FINISHED] Top 35 rows of OOF80_GRAND_SUMMARY.md:"
      head -n 41 "$TRIALS_WORK_DIR/OOF80_GRAND_SUMMARY.md" 2>/dev/null || true
    fi
    if [[ -f "$TRIALS_WORK_DIR/eval_loco/SSL509_CNN_Blob025/official/metrics.csv" ]]; then
      echo ">>> [LOCO 509 SSL Egypt60->China20]:"
      cat "$TRIALS_WORK_DIR/eval_loco/SSL509_CNN_Blob025/official/metrics.csv" || true
    fi
  fi
  local cur_sig
  cur_sig="$(find "$RES_SSL" "$RES_A" -name summary.json 2>/dev/null | sort | tr '\n' '|' || true)"
  if [[ -z "$LAST_SIG" || "$cur_sig" != "$LAST_SIG" ]]; then
    LAST_SIG="$cur_sig"
    PRINTED_PASS=0
    (
      sleep 30
      EVAL_WORKERS="${EVAL_WORKERS:-6}" nice -n 10 bash "$REPO_ROOT/scripts/eval_ssl_and_superens.sh" || true
      EVAL_WORKERS="${EVAL_WORKERS:-6}" nice -n 10 bash "$REPO_ROOT/scripts/eval_80case_superens.sh" || true
    ) >>"$CPU_EVAL_LOG" 2>&1 &
    CPU_EVAL_PID="$!"
    echo "  [bg-cpu-eval] Started pass (pid=$CPU_EVAL_PID, log=$CPU_EVAL_LOG)"
  fi
}

while true; do
  alive=0
  for pid in "${PIDS[@]}"; do kill -0 "$pid" 2>/dev/null && alive=$((alive + 1)); done
  echo "--- [HEARTBEAT $(date -u '+%H:%M:%S UTC') | $TAG | alive=$alive/$NSLOTS] ---"
  nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.total,temperature.gpu --format=csv,noheader 2>/dev/null || true
  for i in "${!PIDS[@]}"; do
    st="DONE"; kill -0 "${PIDS[$i]}" 2>/dev/null && st="RUN "
    ll="$(grep -E "Epoch |Pseudo dice|Yayy|LAUNCH|RETRY|SKIP|ERROR|Traceback|Exception" "${LOGS[$i]}" 2>/dev/null | tail -n 2 | tr '\n' ' ' | cut -c1-210 || true)"
    [[ -z "$ll" ]] && ll="$(tail -n 1 "${LOGS[$i]}" 2>/dev/null | cut -c1-210 || true)"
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

for i in "${!PIDS[@]}"; do
  if ! wait "${PIDS[$i]}"; then
    echo "!!! [$TAG] slot $i FAILED! Tail of ${LOGS[$i]}:"
    tail -n 50 "${LOGS[$i]}" || true
  else
    echo "+++ [$TAG] slot $i SUCCEEDED (${SLOT_ARR[$i]})"
  fi
done

# Bounded post-GPU evaluation (max 25 min so GPUs NEVER trigger Merlin's 2h idle watchdog!)
if [[ -n "$CPU_EVAL_PID" ]] && kill -0 "$CPU_EVAL_PID" 2>/dev/null; then
  echo "[POST-GPU] Waiting up to 900s for active bg-cpu pass..."
  for _ in $(seq 1 30); do
    kill -0 "$CPU_EVAL_PID" 2>/dev/null || break
    sleep 30
  done
fi
echo "[POST-GPU] Running bounded final 80-case summary pass (max 1500s)..."
timeout 1500 env EVAL_WORKERS="${EVAL_WORKERS:-8}" bash "$REPO_ROOT/scripts/eval_80case_superens.sh" || true

if [[ -f "$TRIALS_WORK_DIR/OOF80_GRAND_SUMMARY.md" ]]; then
  echo ">>> [FINAL OOF80_GRAND_SUMMARY.md]:"
  cat "$TRIALS_WORK_DIR/OOF80_GRAND_SUMMARY.md"
fi
echo "========== [WAVE 6 TRACK-B CV5 COMPLETE | $TAG] $(date -u '+%Y-%m-%d %H:%M:%S UTC') =========="
