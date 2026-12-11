#!/usr/bin/env bash
# Standalone 4xB40 Runner for C1_LowRes_raw_b025 (Folds 1, 2, 3, 4 — Global-Abdomen FOV Pure From-Scratch!)
#
# STRICT COMPLIANCE: 100% pure from-scratch, 100% portal-venous-phase CT only, zero external weights/data.
# Completely independent & anytime-stoppable (Fold 0 is ALREADY DONE with #1 raw precision P.5=0.4062, P0=0.5938!).
#
# GPUs 0..3: Train Folds 1, 2, 3, 4 of C1_LowRes_raw_b025 in parallel (~8.5h total!)
# Spare CPUs (while GPUs train):
#   1. Dump saved Step B FINAL Fold-0 Leaderboard (including M5_ResEncXL_raw_b025!) & LOCO_M5L_raw metrics from ByteNAS
#   2. Pool & evaluate newly-completed 5-fold M5_ResEncL_raw_b025_500ep (80 cases: official_raw + nested Hyst v3!)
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

# Auto-detect the EXACT plans file that already finished C1_LowRes_raw_b025 fold_0!
LOWRES_PLANS=""
for lp in nnUNetResEncUNetLPlans nnUNetResEncUNetMPlans nnUNetPlans; do
  if [[ -f "$nnUNet_results/Dataset501_TriALS_Venous/nnUNetTrainer_TriALS_InstVolRaw_250ep__${lp}__3d_lowres/fold_0/validation/summary.json" ]]; then
    LOWRES_PLANS="$lp"
    break
  fi
done
if [[ -z "$LOWRES_PLANS" ]]; then
  LOWRES_PLANS="nnUNetResEncUNetLPlans"
fi
echo "[LowRes CV5] Matched Fold-0 plans: $LOWRES_PLANS"

FOLDS_STR="${FOLDS:-1 2 3 4}"
read -r -a FOLDS_ARR <<< "$FOLDS_STR"
LOG_DIR="$TRIALS_BN_ROOT/job_logs/scratch_lowres_cv5"
mkdir -p "$LOG_DIR"

PIDS=()
for idx in "${!FOLDS_ARR[@]}"; do
  fold="${FOLDS_ARR[$idx]}"
  fdir="$nnUNet_results/Dataset501_TriALS_Venous/nnUNetTrainer_TriALS_InstVolRaw_250ep__${LOWRES_PLANS}__3d_lowres/fold_${fold}"
  (
    if [[ -f "$fdir/validation/summary.json" ]]; then
      echo "[C1_LowRes | fold $fold] Already validated; skipping."
      exit 0
    fi
    extra=()
    if [[ -f "$fdir/checkpoint_final.pth" ]]; then
      extra+=(--val)
    elif [[ -f "$fdir/checkpoint_latest.pth" ]]; then
      extra+=(--c)
    fi
    echo "[C1_LowRes | fold $fold | GPU $idx] nnUNetv2_train 501 3d_lowres $fold -p $LOWRES_PLANS -tr nnUNetTrainer_TriALS_InstVolRaw_250ep --npz ${extra[*]:-}"
    CUDA_VISIBLE_DEVICES="$idx" nnUNetv2_train 501 3d_lowres "$fold" -p "$LOWRES_PLANS" -tr nnUNetTrainer_TriALS_InstVolRaw_250ep --npz ${extra[@]+"${extra[@]}"}
  ) > "$LOG_DIR/fold_${fold}.log" 2>&1 &
  PIDS+=($!)
done

# ------------------------------------------------------------------
# Immediate CPU-side harvest while GPUs 0..3 train (zero GPU idle!)
# ------------------------------------------------------------------
echo "========== [BYTENAS HARVEST: STEP B FINAL (XL) + LOCO_M5L_raw] $(date -u '+%Y-%m-%d %H:%M:%S UTC') =========="
"$EVAL_PY" - <<'PY'
import json, os
from pathlib import Path
from trials_g02.eval.official_eval import compute_course_ranks, parse_official_metrics_csv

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
print("\n>>> [HARVESTED STEP B FINAL FOLD-0 LEADERBOARD (WITH RESENC-XL)]:")
print("| # | Run | " + " | ".join(h for _, h in cols) + " | Mean6 | MeanRank |")
print("| ---: | :--- | " + " | ".join("---:" for _ in cols) + " | ---: | ---: |")
for i, (k, v) in enumerate(ranked.items(), 1):
    m6 = sum(v[c] for c, _ in cols) / 6.0
    print(f"| {i} | `{k}` | " + " | ".join(f"{v[c]:.4f}" for c, _ in cols) + f" | {m6:.4f} | {v['mean_rank']:.3f} |")

# Also dump ResEnc-XL deploy metrics + diagnostics
for name, p in [
    ("XL_cal_v3_summary", ab / "M5_ResEncXL_raw_b025_fold0/calibrated_v3/calibration_summary.json"),
    ("LOCO_M5L_raw_RAW", work / "eval_loco/LOCO_M5L_raw/official_raw/metrics.csv"),
    ("LOCO_M5L_raw_ZS_V2", work / "eval_loco/LOCO_M5L_raw/zeroshot_hyst_v2/transfer_summary.json"),
    ("LOCO_M5L_raw_ZS_V3", work / "eval_loco/LOCO_M5L_raw/zeroshot_hyst_v3/transfer_summary.json"),
    ("LOCO_B1_ZS_V3", work / "eval_loco/LOCO_B1/zeroshot_hyst_v3/transfer_summary.json"),
    ("LOCO_M3_ZS_V3", work / "eval_loco/LOCO_M3/zeroshot_hyst_v3/transfer_summary.json"),
]:
    if p.exists():
        print(f"\n>>> [{name}] ({p}):")
        if p.suffix == ".json":
            d = json.loads(p.read_text())
            for drop in ("fold_results", "per_case", "egypt_cal_ids", "china_test_ids"):
                d.pop(drop, None)
            print(json.dumps(d, indent=2))
        else:
            print(p.read_text().strip())
PY

# Also immediately evaluate newly completed 5-fold M5_ResEncL_raw_b025_500ep on spare CPUs (16 workers)!
GT501="$nnUNet_raw/Dataset501_TriALS_Venous/labelsTr"
SPLITS="$REPO_ROOT/artifacts/splits_5fold.json"
M500_DIR="$nnUNet_results/Dataset501_TriALS_Venous/nnUNetTrainer_TriALS_InstVolRaw_500ep__nnUNetResEncUNetLPlans__3d_fullres"
ok500=1
for fold in 0 1 2 3 4; do
  if [[ ! -f "$M500_DIR/fold_${fold}/validation/summary.json" ]]; then ok500=0; break; fi
done
if (( ok500 == 1 )); then
  echo "========== [EARLY 80-CASE EVAL: M5_ResEncL_raw_b025_500ep] $(date -u '+%Y-%m-%d %H:%M:%S UTC') =========="
  od="$TRIALS_WORK_DIR/eval/M5_ResEncL_raw_b025_500ep"
  mkdir -p "$od/oof_raw_preds" "$od/oof_probs"
  for fold in 0 1 2 3 4; do
    vdir="$M500_DIR/fold_${fold}/validation"
    for f in "$vdir"/TriALS-*.nii.gz; do
      [[ -e "$f" && ! -e "$od/oof_raw_preds/$(basename "$f")" ]] && ln -s "$f" "$od/oof_raw_preds/$(basename "$f")" || true
    done
    for f in "$vdir"/TriALS-*.npz; do
      [[ -e "$f" && ! -e "$od/oof_probs/$(basename "$f")" ]] && ln -s "$f" "$od/oof_probs/$(basename "$f")" || true
    done
  done
  if [[ ! -f "$od/official_raw/metrics.csv" ]]; then
    "$EVAL_PY" -m trials_g02.eval.official_eval --splits-json "$SPLITS" \
      --pred-dir "$od/oof_raw_preds" --gt-dir "$GT501" --metrics-dir "$od/official_raw" || true
    "$EVAL_PY" -m trials_g02.eval.diagnostics --splits-json "$SPLITS" \
      --pred-dir "$od/oof_raw_preds" --gt-dir "$GT501" --out-dir "$od/diagnostics_raw" || true
  fi
  if [[ ! -f "$od/calibrated_v3/nested_oof_official_metrics/metrics.csv" ]]; then
    "$EVAL_PY" -m trials_g02.postprocess.calibrate --splits "$SPLITS" --grid-preset v3 \
      --workers 12 --prob-dir "$od/oof_probs" --gt-dir "$GT501" --out-dir "$od/calibrated_v3" || true
    "$EVAL_PY" -m trials_g02.eval.diagnostics --splits-json "$SPLITS" \
      --pred-dir "$od/calibrated_v3/nested_oof_predictions" --gt-dir "$GT501" --out-dir "$od/diagnostics_v3" || true
  fi
  echo ">>> [80-CASE M5_ResEncL_raw_b025_500ep | RAW]"; cat "$od/official_raw/metrics.csv" || true
  echo ">>> [80-CASE M5_ResEncL_raw_b025_500ep | HYST_V3]"; cat "$od/calibrated_v3/nested_oof_official_metrics/metrics.csv" || true
  echo ">>> [80-CASE M5_ResEncL_raw_b025_500ep | DIAG_V3]"; cat "$od/diagnostics_v3/diagnostics.json" || true
fi

# Heartbeat loop until all 4 C1_LowRes folds finish
while true; do
  alive=0
  for p in "${PIDS[@]}"; do
    if kill -0 "$p" 2>/dev/null; then alive=$((alive + 1)); fi
  done
  echo "--- [HEARTBEAT $(date -u '+%H:%M:%S UTC') | C1_LowRes_raw_b025 | alive=$alive/${#PIDS[@]}] ---"
  nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.total,temperature.gpu --format=csv,noheader || true
  for idx in "${!FOLDS_ARR[@]}"; do
    fold="${FOLDS_ARR[$idx]}"
    st="DONE"; if kill -0 "${PIDS[$idx]}" 2>/dev/null; then st="RUN "; fi
    tail_line="$(grep -E 'Epoch [0-9]+|Pseudo dice|New best|Validation complete|ERROR|Traceback' "$LOG_DIR/fold_${fold}.log" 2>/dev/null | tail -n 2 | tr '\n' ' ' || true)"
    echo "  [lowres fold $fold $st] ${tail_line:0:180}"
  done
  if (( alive == 0 )); then break; fi
  sleep 120
done

FAILED=0
for idx in "${!PIDS[@]}"; do
  fold="${FOLDS_ARR[$idx]}"
  if ! wait "${PIDS[$idx]}"; then
    FAILED=1
    echo "!!! [ERROR | lowres fold $fold] Last 30 lines:"
    tail -n 30 "$LOG_DIR/fold_${fold}.log" 2>/dev/null || true
  fi
done

echo "========== [C1_LowRes_raw_b025 CV5 COMPLETE | FAILED=$FAILED] $(date -u '+%Y-%m-%d %H:%M:%S UTC') =========="
sleep 60
exit "$FAILED"
