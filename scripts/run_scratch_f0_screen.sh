#!/usr/bin/env bash
# Standalone 4xB40 Pure From-Scratch Fold-0 Screening + LOCO ResEnc-L Runner (Step B).
#
# STRICT COMPLIANCE: 100% from scratch, 100% venous-phase CT only, zero external weights/data.
# Completely independent of Step A and Step C — safe to stop or run anytime!
#
# GPU 0: M5_ResEncXL_raw_b025   (Dataset501, ResEnc-XL giant 3D context, 250ep; fallback B2_ResEncL_topk10)
# GPU 1: M5_ResEncL_raw_topk10  (Dataset501, ResEnc-L Raw + Blob025 + TopK-10% CE, 250ep)
# GPU 2: M5_ResEncL_mw_topk10   (Dataset502, ResEnc-L 3-ch MW + OODAug + Blob05 + TopK-10% CE, 250ep)
# GPU 3: C1_LowRes_raw_b025     (Dataset501, 3d_lowres global-abdomen FOV, 250ep)
#        -> followed immediately by LOCO M5_ResEncL_raw_b025 (Dataset511, Egypt 60 -> China 20, 250ep)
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

# Ensure custom trainers are registered into current nnunetv2 environment
python "$REPO_ROOT/scripts/register_trainers.py"

# Ensure Dataset501 has ResEnc-XL plans & 3d_lowres preprocessed (NEVER clobber existing 3d_fullres!)
XL_PLANS_JSON="$nnUNet_preprocessed/Dataset501_TriALS_Venous/nnUNetResEncUNetXLPlans.json"
FULLRES_PP_DIR="$nnUNet_preprocessed/Dataset501_TriALS_Venous/nnUNetPlans_3d_fullres"
if [[ ! -f "$XL_PLANS_JSON" ]]; then
  echo "[Prep] Planning Dataset501 for nnUNetPlannerResEncXL (--no_pp to preserve existing nnUNetPlans_3d_fullres)..."
  nnUNetv2_plan_and_preprocess -d 501 -pl nnUNetPlannerResEncXL --no_pp || true
fi
if (( $(ls -1 "$FULLRES_PP_DIR"/*.b2nd 2>/dev/null | wc -l || true) < 160 )); then
  echo "[Prep] Preprocessing missing Dataset501 3d_fullres cases..."
  nnUNetv2_preprocess -d 501 -plans_name nnUNetResEncUNetXLPlans -c 3d_fullres -np 16 || true
fi

# Detect which Dataset501 plans file offers a genuine 3d_lowres global-FOV config
LOWRES_PLANS="$(
  "$EVAL_PY" -c "
import json
from pathlib import Path
pp = Path('$nnUNet_preprocessed/Dataset501_TriALS_Venous')
for name in ('nnUNetResEncUNetLPlans', 'nnUNetResEncUNetMPlans', 'nnUNetPlans'):
    p = pp / f'{name}.json'
    if p.exists():
        cfgs = json.loads(p.read_text()).get('configurations', {})
        if '3d_lowres' in cfgs:
            print(name)
            break
" 2>/dev/null || true
)"
if [[ -n "$LOWRES_PLANS" && ! -d "$nnUNet_preprocessed/Dataset501_TriALS_Venous/${LOWRES_PLANS}_3d_lowres" ]]; then
  echo "[Prep] Preprocessing Dataset501 3d_lowres under $LOWRES_PLANS..."
  nnUNetv2_preprocess -d 501 -plans_name "$LOWRES_PLANS" -c 3d_lowres -np 16 || true
fi
echo "[Prep] Detected LOWRES_PLANS=${LOWRES_PLANS:-NONE}"

# Ensure Dataset511 (LOCO Raw HU, Egypt 60 -> China 20) exists & has ResEnc-L preprocessed
if [[ ! -f "$nnUNet_preprocessed/Dataset511_TriALS_Venous_LOCO/nnUNetResEncUNetLPlans.json" ]]; then
  echo "[Prep] Preparing Dataset511 (LOCO Raw HU, 100% venous) for ResEnc-L..."
  mkdir -p "$nnUNet_raw/Dataset511_TriALS_Venous_LOCO"
  ln -sfn "$nnUNet_raw/Dataset501_TriALS_Venous/imagesTr" "$nnUNet_raw/Dataset511_TriALS_Venous_LOCO/imagesTr"
  ln -sfn "$nnUNet_raw/Dataset501_TriALS_Venous/labelsTr" "$nnUNet_raw/Dataset511_TriALS_Venous_LOCO/labelsTr"
  cp -f "$nnUNet_raw/Dataset501_TriALS_Venous/dataset.json" "$nnUNet_raw/Dataset511_TriALS_Venous_LOCO/dataset.json"
  nnUNetv2_plan_and_preprocess -d 511 -pl nnUNetPlannerResEncL -c 3d_fullres -np 16 || true
  cp -f "$REPO_ROOT/artifacts/splits_loco_egypt2china.json" "$nnUNet_preprocessed/Dataset511_TriALS_Venous_LOCO/splits_final.json"
fi

# Ensure frozen 5-fold splits on 501 & 502
cp -f "$REPO_ROOT/artifacts/splits_5fold.json" "$nnUNet_preprocessed/Dataset501_TriALS_Venous/splits_final.json"
cp -f "$REPO_ROOT/artifacts/splits_5fold.json" "$nnUNet_preprocessed/Dataset502_TriALS_Venous_MW/splits_final.json"

LOG_DIR="$TRIALS_BN_ROOT/job_logs/scratch_f0_screen"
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
  CUDA_VISIBLE_DEVICES="$gpu" nnUNetv2_train "$dsid" "$cfg" "$fold" -p "$plans" -tr "$tr" --npz "${extra[@]}"
}

# Slot 0: ResEnc-XL Raw+Blob025 (falls back to B2_ResEncL_topk10 if XL plan missing/OOM)
(
  if [[ -f "$XL_PLANS_JSON" ]]; then
    train_one 0 "Dataset501_TriALS_Venous" "3d_fullres" 0 "nnUNetResEncUNetXLPlans" "nnUNetTrainer_TriALS_InstVolRaw_250ep" "M5_ResEncXL_raw_b025" \
      || train_one 0 "Dataset501_TriALS_Venous" "3d_fullres" 0 "nnUNetResEncUNetLPlans" "nnUNetTrainer_TriALS_TopK10_250ep" "B2_ResEncL_topk10"
  else
    train_one 0 "Dataset501_TriALS_Venous" "3d_fullres" 0 "nnUNetResEncUNetLPlans" "nnUNetTrainer_TriALS_TopK10_250ep" "B2_ResEncL_topk10"
  fi
) > "$LOG_DIR/slot0.log" 2>&1 &
P0=$!

# Slot 1: ResEnc-L Raw + Blob025 + TopK-10% CE
(
  train_one 1 "Dataset501_TriALS_Venous" "3d_fullres" 0 "nnUNetResEncUNetLPlans" "nnUNetTrainer_TriALS_InstVolRawTopK10_250ep" "M5_ResEncL_raw_topk10"
) > "$LOG_DIR/slot1.log" 2>&1 &
P1=$!

# Slot 2: ResEnc-L 3-ch MW + OODAug + Blob05 + TopK-10% CE
(
  train_one 2 "Dataset502_TriALS_Venous_MW" "3d_fullres" 0 "nnUNetResEncUNetLPlans" "nnUNetTrainer_TriALS_InstVolBlobTopK10_250ep" "M5_ResEncL_mw_topk10"
) > "$LOG_DIR/slot2.log" 2>&1 &
P2=$!

# Slot 3: Global-FOV 3d_lowres (501, auto-detected plans; fallback standard PlainConvUNet Raw+Blob025) + LOCO M5_ResEncL_raw_b025 (511)
(
  if [[ -n "$LOWRES_PLANS" && -d "$nnUNet_preprocessed/Dataset501_TriALS_Venous/${LOWRES_PLANS}_3d_lowres" ]]; then
    train_one 3 "Dataset501_TriALS_Venous" "3d_lowres" 0 "$LOWRES_PLANS" "nnUNetTrainer_TriALS_InstVolRaw_250ep" "C1_LowRes_raw_b025" || true
  else
    train_one 3 "Dataset501_TriALS_Venous" "3d_fullres" 0 "nnUNetPlans" "nnUNetTrainer_TriALS_InstVolRaw_250ep" "C1_PlainUNet_raw_b025" || true
  fi
  cp -f "$REPO_ROOT/artifacts/splits_loco_egypt2china.json" "$nnUNet_preprocessed/Dataset511_TriALS_Venous_LOCO/splits_final.json"
  train_one 3 "Dataset511_TriALS_Venous_LOCO" "3d_fullres" 0 "nnUNetResEncUNetLPlans" "nnUNetTrainer_TriALS_InstVolRaw_250ep" "LOCO_M5L_raw_b025"
) > "$LOG_DIR/slot3.log" 2>&1 &
P3=$!

# Heartbeat monitor while all 4 GPUs train
PIDS=($P0 $P1 $P2 $P3)
while true; do
  alive=0
  for p in "${PIDS[@]}"; do kill -0 "$p" 2>/dev/null && alive=$((alive + 1)); done
  echo "--- [HEARTBEAT $(date -u '+%H:%M:%S UTC') | scratch_f0_screen | alive=$alive/4] ---"
  nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.total,temperature.gpu --format=csv,noheader || true
  for s in 0 1 2 3; do
    st="DONE"; kill -0 "${PIDS[$s]}" 2>/dev/null && st="RUN "
    tail_line="$(grep -E 'Epoch [0-9]+|Pseudo dice|New best|Validation complete|ERROR|Traceback' "$LOG_DIR/slot${s}.log" 2>/dev/null | tail -n 2 | tr '\n' ' ' || true)"
    echo "  [slot $s $st] ${tail_line:0:180}"
  done
  (( alive == 0 )) && break
  sleep 120
done

wait $P0 || true; wait $P1 || true; wait $P2 || true; wait $P3 || true

echo "========== [STEP B FOLD-0 SCREENING OFFICIAL EVAL] $(date -u '+%Y-%m-%d %H:%M:%S UTC') =========="
GT501="$nnUNet_raw/Dataset501_TriALS_Venous/labelsTr"
SPLITS="$REPO_ROOT/artifacts/splits_5fold.json"
SPLITS_LOCO="$REPO_ROOT/artifacts/splits_loco_egypt2china.json"

eval_f0() {
  local tag="$1" vdir="$2"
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
      --grid-preset v3 --workers 16 --prob-dir "$vdir" --gt-dir "$GT501" --out-dir "$ob/calibrated_v3" || true
  fi
}

eval_f0 "M5_ResEncXL_raw_b025"  "$nnUNet_results/Dataset501_TriALS_Venous/nnUNetTrainer_TriALS_InstVolRaw_250ep__nnUNetResEncUNetXLPlans__3d_fullres/fold_0/validation"
eval_f0 "B2_ResEncL_topk10"     "$nnUNet_results/Dataset501_TriALS_Venous/nnUNetTrainer_TriALS_TopK10_250ep__nnUNetResEncUNetLPlans__3d_fullres/fold_0/validation"
eval_f0 "M5_ResEncL_raw_topk10" "$nnUNet_results/Dataset501_TriALS_Venous/nnUNetTrainer_TriALS_InstVolRawTopK10_250ep__nnUNetResEncUNetLPlans__3d_fullres/fold_0/validation"
eval_f0 "M5_ResEncL_mw_topk10"  "$nnUNet_results/Dataset502_TriALS_Venous_MW/nnUNetTrainer_TriALS_InstVolBlobTopK10_250ep__nnUNetResEncUNetLPlans__3d_fullres/fold_0/validation"
if [[ -n "$LOWRES_PLANS" ]]; then
  eval_f0 "C1_LowRes_raw_b025"  "$nnUNet_results/Dataset501_TriALS_Venous/nnUNetTrainer_TriALS_InstVolRaw_250ep__${LOWRES_PLANS}__3d_lowres/fold_0/validation"
else
  eval_f0 "C1_PlainUNet_raw_b025" "$nnUNet_results/Dataset501_TriALS_Venous/nnUNetTrainer_TriALS_InstVolRaw_250ep__nnUNetPlans__3d_fullres/fold_0/validation"
fi

# Print clean Fold-0 screening summary
"$EVAL_PY" - <<'PY'
import os
from pathlib import Path
from trials_g02.eval.official_eval import compute_course_ranks, parse_official_metrics_csv

work = Path(os.environ["TRIALS_WORK_DIR"])
ab = work / "eval_ablation"
cands = {}
for tag in (
    "B0", "B1", "M3", "B2_ResEncL", "M5_ResEncL_raw_b025", "M5_ResEncL_b05",
    "M5_ResEncXL_raw_b025", "B2_ResEncL_topk10", "M5_ResEncL_raw_topk10",
    "M5_ResEncL_mw_topk10", "C1_LowRes_raw_b025", "C1_PlainUNet_raw_b025",
    "ENS_M5Lraw_M5Lrawb025_M5Lb05_B2L_M3",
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
print("\n>>> [STEP B PURE FROM-SCRATCH FOLD-0 SCREENING LEADERBOARD]:")
print("| # | Run | " + " | ".join(h for _, h in cols) + " | Mean6 | MeanRank |")
print("| ---: | :--- | " + " | ".join("---:" for _ in cols) + " | ---: | ---: |")
for i, (k, v) in enumerate(ranked.items(), 1):
    m6 = sum(v[c] for c, _ in cols) / 6.0
    print(f"| {i} | `{k}` | " + " | ".join(f"{v[c]:.4f}" for c, _ in cols) + f" | {m6:.4f} | {v['mean_rank']:.3f} |")
PY

# Evaluate LOCO M5_ResEncL_raw_b025 if finished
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
    [[ -f "$fp" ]] && echo ">>> [LOCO_M5L_raw | $lbl]" && cat "$fp"
  done
fi

echo "========== [STEP B COMPLETE] $(date -u '+%Y-%m-%d %H:%M:%S UTC') =========="
sleep 60
