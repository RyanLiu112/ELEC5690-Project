#!/usr/bin/env bash
# Standalone 2xB40 Resume & Finish Runner for ResEnc-XL + LOCO M5_ResEncL_raw_b025 + Step B Fold-0 Eval.
#
# STRICT COMPLIANCE: 100% pure from-scratch, 100% portal-venous-phase CT only, zero external weights/data.
# GPU 0: Resumes M5_ResEncXL_raw_b025 (Dataset501, 224x256x224) with --c (zero lost epochs)
# GPU 1: Trains/resumes LOCO M5_ResEncL_raw_b025 (Dataset511, Egypt 60 -> China 20, 250ep)
# After both GPUs finish: evaluates ALL completed Step B Fold-0 models + LOCO M5L_raw (RAW, ZS v2/v3).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
export REPO_ROOT
export TRIALS_BN_ROOT="${TRIALS_BN_ROOT:-/mnt/bn/videocut-dreamina/lrz}"
export TRIALS_WORK_DIR="${TRIALS_WORK_DIR:-$TRIALS_BN_ROOT/ELEC5690-Project/work}"
[[ -d /opt/trials_venv/bin ]] && export PATH="/opt/trials_venv/bin:$PATH"
source "$SCRIPT_DIR/env.sh"

EVAL_PY="/opt/trials_venv/bin/python"
[[ -x "$EVAL_PY" ]] || EVAL_PY="$(command -v python3)"
export nnUNet_n_proc_DA=8
export nnUNet_compile=false
export OMP_NUM_THREADS=4
export MPLCONFIGDIR="/tmp/matplotlib"
mkdir -p "$MPLCONFIGDIR"

python "$REPO_ROOT/scripts/register_trainers.py"
cp -f "$REPO_ROOT/artifacts/splits_5fold.json" "$nnUNet_preprocessed/Dataset501_TriALS_Venous/splits_final.json"
cp -f "$REPO_ROOT/artifacts/splits_loco_egypt2china.json" "$nnUNet_preprocessed/Dataset511_TriALS_Venous_LOCO/splits_final.json"

LOG_DIR="$TRIALS_BN_ROOT/job_logs/scratch_xl_loco"
mkdir -p "$LOG_DIR"

train_one() {
  local gpu="$1" ds="$2" cfg="$3" fold="$4" plans="$5" tr="$6" tag="$7"
  local fdir="$nnUNet_results/$ds/${tr}__${plans}__${cfg}/fold_${fold}"
  if [[ -f "$fdir/validation/summary.json" ]]; then
    echo "[$tag] Already validated ($fdir/validation/summary.json); skipping."
    return 0
  fi
  local extra=()
  if [[ -f "$fdir/checkpoint_final.pth" ]]; then
    extra+=(--val)
  elif [[ -f "$fdir/checkpoint_latest.pth" ]]; then
    extra+=(--c)
  fi
  local dsid="${ds#Dataset}"; dsid="${dsid%%_*}"
  echo "[$tag | GPU $gpu] nnUNetv2_train $dsid $cfg $fold -p $plans -tr $tr --npz ${extra[*]:-}"
  CUDA_VISIBLE_DEVICES="$gpu" nnUNetv2_train "$dsid" "$cfg" "$fold" -p "$plans" -tr "$tr" --npz ${extra[@]+"${extra[@]}"}
}

# Start both GPU training jobs immediately so GPUs stay 100% utilized
(
  train_one 0 "Dataset501_TriALS_Venous" "3d_fullres" 0 "nnUNetResEncUNetXLPlans" "nnUNetTrainer_TriALS_InstVolRaw_250ep" "M5_ResEncXL_raw_b025"
) > "$LOG_DIR/slot0_xl.log" 2>&1 &
P0=$!

(
  train_one 1 "Dataset511_TriALS_Venous_LOCO" "3d_fullres" 0 "nnUNetResEncUNetLPlans" "nnUNetTrainer_TriALS_InstVolRaw_250ep" "LOCO_M5L_raw_b025"
) > "$LOG_DIR/slot1_loco.log" 2>&1 &
P1=$!

GT501="$nnUNet_raw/Dataset501_TriALS_Venous/labelsTr"
SPLITS="$REPO_ROOT/artifacts/splits_5fold.json"
SPLITS_LOCO="$REPO_ROOT/artifacts/splits_loco_egypt2china.json"

eval_f0() {
  local tag="$1" vdir="$2" workers="${3:-8}"
  [[ -f "$vdir/summary.json" ]] || return 0
  local ob="$TRIALS_WORK_DIR/eval_ablation/${tag}_fold0"
  if [[ ! -f "$ob/official/metrics.csv" ]]; then
    "$EVAL_PY" -m trials_g02.eval.official_eval --splits-json "$SPLITS" --fold 0 \
      --pred-dir "$vdir" --gt-dir "$GT501" --metrics-dir "$ob/official" || true
    "$EVAL_PY" -m trials_g02.eval.diagnostics --splits-json "$SPLITS" --fold 0 \
      --pred-dir "$vdir" --gt-dir "$GT501" --out-dir "$ob/diagnostics" || true
  fi
  if [[ ! -f "$ob/calibrated_v3/nested_oof_official_metrics/metrics.csv" ]]; then
    "$EVAL_PY" -m trials_g02.postprocess.calibrate --splits "$SPLITS" --fold 0 --inner-k 4 \
      --grid-preset v3 --workers "$workers" --prob-dir "$vdir" --gt-dir "$GT501" --out-dir "$ob/calibrated_v3" || true
  fi
}

print_f0_leaderboard() {
  local title="$1"
  "$EVAL_PY" - "$title" <<'PY'
import os, sys
from pathlib import Path
from trials_g02.eval.official_eval import compute_course_ranks, parse_official_metrics_csv

title = sys.argv[1]
work = Path(os.environ["TRIALS_WORK_DIR"])
ab = work / "eval_ablation"
cands = {}
for tag in (
    "B0", "B1", "M3", "B2_ResEncL", "M5_ResEncL_raw_b025", "M5_ResEncL_b05",
    "M5_ResEncXL_raw_b025", "M5_ResEncL_raw_topk10", "M5_ResEncL_mw_topk10",
    "C1_LowRes_raw_b025", "ENS_M5Lraw_M5Lrawb025_M5Lb05_B2L_M3",
):
    for sub in ("official", "calibrated_v3/nested_oof_official_metrics", "hysteresis_v2_innercv/nested_oof_official_metrics"):
        p = ab / f"{tag}_fold0" / sub / "metrics.csv"
        if p.exists():
            cands[f"{tag}/{sub.split('/')[0]}"] = parse_official_metrics_csv(p)

ranked = compute_course_ranks(cands)
cols = [
    ("lesion_dice_per_case", "Dice/c"),
    ("lesion_dice", "LesDice"),
    ("lesion_precision", "Prec>.5"),
    ("lesion_precision_greater_zero", "Prec>0"),
    ("lesion_recall", "Rec>.5"),
    ("lesion_recall_greater_zero", "Rec>0"),
]
print(f"\n>>> [{title}]:")
print("| # | Run | " + " | ".join(h for _, h in cols) + " | Mean6 | MeanRank |")
print("| ---: | :--- | " + " | ".join("---:" for _ in cols) + " | ---: | ---: |")
for i, (k, v) in enumerate(ranked.items(), 1):
    m6 = sum(v[c] for c, _ in cols) / 6.0
    print(f"| {i} | `{k}` | " + " | ".join(f"{v[c]:.4f}" for c, _ in cols) + f" | {m6:.4f} | {v['mean_rank']:.3f} |")
PY
}

# Early CPU-side official Fold-0 eval on the 3 already-finished Step B models while GPUs 0 & 1 train!
echo "========== [EARLY STEP B FOLD-0 EVAL (3 COMPLETED MODELS)] $(date -u '+%Y-%m-%d %H:%M:%S UTC') =========="
eval_f0 "M5_ResEncL_raw_topk10" "$nnUNet_results/Dataset501_TriALS_Venous/nnUNetTrainer_TriALS_InstVolRawTopK10_250ep__nnUNetResEncUNetLPlans__3d_fullres/fold_0/validation" 8
eval_f0 "M5_ResEncL_mw_topk10"  "$nnUNet_results/Dataset502_TriALS_Venous_MW/nnUNetTrainer_TriALS_InstVolBlobTopK10_250ep__nnUNetResEncUNetLPlans__3d_fullres/fold_0/validation" 8
for lp in nnUNetResEncUNetLPlans nnUNetResEncUNetMPlans nnUNetPlans; do
  v="$nnUNet_results/Dataset501_TriALS_Venous/nnUNetTrainer_TriALS_InstVolRaw_250ep__${lp}__3d_lowres/fold_0/validation"
  if [[ -f "$v/summary.json" ]]; then
    eval_f0 "C1_LowRes_raw_b025" "$v" 8
    break
  fi
done
print_f0_leaderboard "STEP B INTERIM PURE FROM-SCRATCH FOLD-0 LEADERBOARD"

PIDS=($P0 $P1)
LOGS=("$LOG_DIR/slot0_xl.log" "$LOG_DIR/slot1_loco.log")
TAGS=("M5_ResEncXL_raw_b025" "LOCO_M5L_raw_b025")

while true; do
  alive=0
  for p in "${PIDS[@]}"; do
    if kill -0 "$p" 2>/dev/null; then alive=$((alive + 1)); fi
  done
  echo "--- [HEARTBEAT $(date -u '+%H:%M:%S UTC') | scratch_xl_loco | alive=$alive/2] ---"
  nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.total,temperature.gpu --format=csv,noheader || true
  for s in 0 1; do
    st="DONE"; if kill -0 "${PIDS[$s]}" 2>/dev/null; then st="RUN "; fi
    tail_line="$(grep -E 'Epoch [0-9]+|Pseudo dice|New best|Validation complete|ERROR|Traceback' "${LOGS[$s]}" 2>/dev/null | tail -n 2 | tr '\n' ' ' || true)"
    echo "  [${TAGS[$s]} $st] ${tail_line:0:180}"
  done
  if (( alive == 0 )); then break; fi
  sleep 120
done

for s in 0 1; do
  if ! wait "${PIDS[$s]}"; then
    echo "!!! [ERROR | ${TAGS[$s]}] Last 30 lines:"
    tail -n 30 "${LOGS[$s]}" 2>/dev/null || true
  fi
done

echo "========== [STEP B COMPLETE OFFICIAL FOLD-0 & LOCO EVAL] $(date -u '+%Y-%m-%d %H:%M:%S UTC') =========="
eval_f0 "M5_ResEncXL_raw_b025"  "$nnUNet_results/Dataset501_TriALS_Venous/nnUNetTrainer_TriALS_InstVolRaw_250ep__nnUNetResEncUNetXLPlans__3d_fullres/fold_0/validation" 16
eval_f0 "M5_ResEncL_raw_topk10" "$nnUNet_results/Dataset501_TriALS_Venous/nnUNetTrainer_TriALS_InstVolRawTopK10_250ep__nnUNetResEncUNetLPlans__3d_fullres/fold_0/validation" 16
eval_f0 "M5_ResEncL_mw_topk10"  "$nnUNet_results/Dataset502_TriALS_Venous_MW/nnUNetTrainer_TriALS_InstVolBlobTopK10_250ep__nnUNetResEncUNetLPlans__3d_fullres/fold_0/validation" 16
for lp in nnUNetResEncUNetLPlans nnUNetResEncUNetMPlans nnUNetPlans; do
  v="$nnUNet_results/Dataset501_TriALS_Venous/nnUNetTrainer_TriALS_InstVolRaw_250ep__${lp}__3d_lowres/fold_0/validation"
  if [[ -f "$v/summary.json" ]]; then
    eval_f0 "C1_LowRes_raw_b025" "$v" 16
    break
  fi
done
print_f0_leaderboard "STEP B FINAL PURE FROM-SCRATCH FOLD-0 SCREENING LEADERBOARD"

LOCO_V="$nnUNet_results/Dataset511_TriALS_Venous_LOCO/nnUNetTrainer_TriALS_InstVolRaw_250ep__nnUNetResEncUNetLPlans__3d_fullres/fold_0/validation"
SRC_V="$nnUNet_results/Dataset501_TriALS_Venous/nnUNetTrainer_TriALS_InstVolRaw_250ep__nnUNetResEncUNetLPlans__3d_fullres/fold_0/validation"
if [[ -f "$LOCO_V/summary.json" ]]; then
  lob="$TRIALS_WORK_DIR/eval_loco/LOCO_M5L_raw"
  "$EVAL_PY" -m trials_g02.eval.official_eval --splits-json "$SPLITS_LOCO" --fold 0 \
    --pred-dir "$LOCO_V" --gt-dir "$GT501" --metrics-dir "$lob/official_raw" || true
  for preset in v2 v3; do
    "$EVAL_PY" "$REPO_ROOT/scripts/eval_loco_transfer.py" \
      --source-prob-dir "$SRC_V" --loco-prob-dir "$LOCO_V" \
      --splits-5fold "$SPLITS" --splits-loco "$SPLITS_LOCO" \
      --gt-dir "$GT501" --grid-preset "$preset" --workers 16 --out-dir "$lob/zeroshot_hyst_${preset}" || true
  done
  for sub in "RAW:$lob/official_raw/metrics.csv" "ZS_V2:$lob/zeroshot_hyst_v2/metrics.csv" "ZS_V3:$lob/zeroshot_hyst_v3/metrics.csv"; do
    lbl="${sub%%:*}"; fp="${sub#*:}"
    if [[ -f "$fp" ]]; then echo ">>> [LOCO_M5L_raw | $lbl]"; cat "$fp"; fi
  done
fi

echo "========== [STEP B XL+LOCO COMPLETE] $(date -u '+%Y-%m-%d %H:%M:%S UTC') =========="
sleep 60
