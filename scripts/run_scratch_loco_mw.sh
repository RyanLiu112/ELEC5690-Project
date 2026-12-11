#!/usr/bin/env bash
# Standalone 1xB40 Pure From-Scratch Cross-Center LOCO MW Runner (Egypt 60 -> China 20, Dataset512).
#
# STRICT COMPLIANCE: 100% pure from-scratch, 100% portal-venous-phase CT only, zero external weights/data.
# Trains LOCO M5_ResEncL_b05 (3-ch Multi-Window + OODAug + Convex Blob 0.50, 250ep) on Dataset512,
# then evaluates LOCO_M5L_mw AND Dual-Representation LOCO_ENS(M5L_raw + M5L_mw) with zero-shot Egypt->China Hyst v2/v3!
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

# Ensure Dataset512 (LOCO 3-ch MW, Egypt 60 -> China 20) has ResEnc-L plans without clobbering existing .b2nd
DS512_PP="$nnUNet_preprocessed/Dataset512_TriALS_Venous_MW_LOCO"
if [[ ! -f "$DS512_PP/nnUNetResEncUNetLPlans.json" ]]; then
  echo "[Prep] Planning Dataset512 for nnUNetPlannerResEncL..."
  if [[ ! -d "$nnUNet_raw/Dataset512_TriALS_Venous_MW_LOCO" ]]; then
    mkdir -p "$nnUNet_raw/Dataset512_TriALS_Venous_MW_LOCO"
    ln -sfn "$nnUNet_raw/Dataset502_TriALS_Venous_MW/imagesTr" "$nnUNet_raw/Dataset512_TriALS_Venous_MW_LOCO/imagesTr"
    ln -sfn "$nnUNet_raw/Dataset502_TriALS_Venous_MW/labelsTr" "$nnUNet_raw/Dataset512_TriALS_Venous_MW_LOCO/labelsTr"
    cp -f "$nnUNet_raw/Dataset502_TriALS_Venous_MW/dataset.json" "$nnUNet_raw/Dataset512_TriALS_Venous_MW_LOCO/dataset.json"
  fi
  if (( $(ls -1 "$DS512_PP/nnUNetPlans_3d_fullres"/*.b2nd 2>/dev/null | wc -l || true) >= 160 )); then
    nnUNetv2_plan_and_preprocess -d 512 -pl nnUNetPlannerResEncL --no_pp
  else
    nnUNetv2_plan_and_preprocess -d 512 -pl nnUNetPlannerResEncL -c 3d_fullres -np 16
  fi
fi
cp -f "$REPO_ROOT/artifacts/splits_loco_egypt2china.json" "$DS512_PP/splits_final.json"

LOG_DIR="$TRIALS_BN_ROOT/job_logs/scratch_loco_mw"
mkdir -p "$LOG_DIR"

FDIR="$nnUNet_results/Dataset512_TriALS_Venous_MW_LOCO/nnUNetTrainer_TriALS_InstVolBlob_250ep__nnUNetResEncUNetLPlans__3d_fullres/fold_0"
if [[ ! -f "$FDIR/validation/summary.json" ]]; then
  extra=()
  if [[ -f "$FDIR/checkpoint_final.pth" ]]; then
    extra+=(--val)
  elif [[ -f "$FDIR/checkpoint_latest.pth" ]]; then
    extra+=(--c)
  fi
  echo "[LOCO_M5L_mw | GPU 0] nnUNetv2_train 512 3d_fullres 0 -p nnUNetResEncUNetLPlans -tr nnUNetTrainer_TriALS_InstVolBlob_250ep --npz ${extra[*]:-}"
  CUDA_VISIBLE_DEVICES=0 nnUNetv2_train 512 3d_fullres 0 -p nnUNetResEncUNetLPlans -tr nnUNetTrainer_TriALS_InstVolBlob_250ep --npz ${extra[@]+"${extra[@]}"} > "$LOG_DIR/train.log" 2>&1 &
  TPID=$!
  while kill -0 "$TPID" 2>/dev/null; do
    echo "--- [HEARTBEAT $(date -u '+%H:%M:%S UTC') | LOCO_M5L_mw] ---"
    nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.total,temperature.gpu --format=csv,noheader || true
    tail_line="$(grep -E 'Epoch [0-9]+|Pseudo dice|New best|Validation complete|ERROR|Traceback' "$LOG_DIR/train.log" 2>/dev/null | tail -n 2 | tr '\n' ' ' || true)"
    echo "  [LOCO_M5L_mw RUN] ${tail_line:0:180}"
    sleep 120
  done
  if ! wait "$TPID"; then
    echo "!!! [ERROR | LOCO_M5L_mw] Last 30 lines:"
    tail -n 30 "$LOG_DIR/train.log" 2>/dev/null || true
    exit 1
  fi
fi

echo "========== [LOCO_M5L_mw & DUAL-REP LOCO ENSEMBLE EVAL] $(date -u '+%Y-%m-%d %H:%M:%S UTC') =========="
GT501="$nnUNet_raw/Dataset501_TriALS_Venous/labelsTr"
SPLITS="$REPO_ROOT/artifacts/splits_5fold.json"
SPLITS_LOCO="$REPO_ROOT/artifacts/splits_loco_egypt2china.json"

SRC_MW="$nnUNet_results/Dataset502_TriALS_Venous_MW/nnUNetTrainer_TriALS_InstVolBlob_250ep__nnUNetResEncUNetLPlans__3d_fullres/fold_0/validation"
LOCO_MW="$FDIR/validation"
SRC_RAW="$nnUNet_results/Dataset501_TriALS_Venous/nnUNetTrainer_TriALS_InstVolRaw_250ep__nnUNetResEncUNetLPlans__3d_fullres/fold_0/validation"
LOCO_RAW="$nnUNet_results/Dataset511_TriALS_Venous_LOCO/nnUNetTrainer_TriALS_InstVolRaw_250ep__nnUNetResEncUNetLPlans__3d_fullres/fold_0/validation"

# 1. Single LOCO_M5L_mw
LOB="$TRIALS_WORK_DIR/eval_loco/LOCO_M5L_mw"
"$EVAL_PY" -m trials_g02.eval.official_eval --splits-json "$SPLITS_LOCO" --fold 0 \
  --pred-dir "$LOCO_MW" --gt-dir "$GT501" --metrics-dir "$LOB/official_raw" || true
for preset in v2 v3; do
  "$EVAL_PY" "$REPO_ROOT/scripts/eval_loco_transfer.py" \
    --source-prob-dir "$SRC_MW" --loco-prob-dir "$LOCO_MW" \
    --splits-5fold "$SPLITS" --splits-loco "$SPLITS_LOCO" \
    --gt-dir "$GT501" --grid-preset "$preset" --workers 16 --out-dir "$LOB/zeroshot_hyst_${preset}" || true
done

# 2. Dual-Representation LOCO Ensemble (LOCO_M5L_raw + LOCO_M5L_mw), Egypt-calibrated zero-shot transfer!
if [[ -f "$LOCO_RAW/summary.json" && -f "$LOCO_MW/summary.json" && -f "$SRC_RAW/summary.json" && -f "$SRC_MW/summary.json" ]]; then
  for fusion in arith hybrid; do
    EOB="$TRIALS_WORK_DIR/eval_loco/LOCO_ENS_M5Lraw_M5Lmw_${fusion}"
    # Fuse Egypt calibration source (Fold-0 16 cases; eval_loco_transfer only reads the 12 Egypt cases!)
    "$EVAL_PY" "$REPO_ROOT/scripts/eval_ensemble.py" \
      --prob-dirs "$SRC_RAW" "$SRC_MW" --fusion "$fusion" \
      --splits-json "$SPLITS" --fold 0 --gt-dir "$GT501" --out-dir "$EOB/src_f0" --save-probs --workers 16 || true
    # Fuse 20 unseen China LOCO scans
    "$EVAL_PY" "$REPO_ROOT/scripts/eval_ensemble.py" \
      --prob-dirs "$LOCO_RAW" "$LOCO_MW" --fusion "$fusion" \
      --splits-json "$SPLITS_LOCO" --fold 0 --gt-dir "$GT501" --out-dir "$EOB/official_raw" --save-probs --workers 16 || true
    for preset in v2 v3; do
      "$EVAL_PY" "$REPO_ROOT/scripts/eval_loco_transfer.py" \
        --source-prob-dir "$EOB/src_f0/probs_fused" --loco-prob-dir "$EOB/official_raw/probs_fused" \
        --splits-5fold "$SPLITS" --splits-loco "$SPLITS_LOCO" \
        --gt-dir "$GT501" --grid-preset "$preset" --workers 16 --out-dir "$EOB/zeroshot_hyst_${preset}" || true
    done
  done
fi

# 3. Print complete Pure From-Scratch LOCO Cross-Center OOD Summary Table
"$EVAL_PY" - <<'PY'
import os
from pathlib import Path
from trials_g02.eval.official_eval import compute_course_ranks, parse_official_metrics_csv

work = Path(os.environ["TRIALS_WORK_DIR"]) / "eval_loco"
cands = {}
for tag in ("LOCO_B1", "LOCO_M3", "LOCO_M5L_raw", "LOCO_M5L_mw", "LOCO_ENS_M5Lraw_M5Lmw_arith", "LOCO_ENS_M5Lraw_M5Lmw_hybrid"):
    for lbl, rel in [("raw", "official_raw/metrics.csv"), ("raw", "official_raw/official_argmax/metrics.csv"), ("zs_v2", "zeroshot_hyst_v2/metrics.csv"), ("zs_v3", "zeroshot_hyst_v3/metrics.csv")]:
        p = work / tag / rel
        if p.exists() and f"{tag}/{lbl}" not in cands:
            cands[f"{tag}/{lbl}"] = parse_official_metrics_csv(p)

ranked = compute_course_ranks(cands)
cols = [
    ("lesion_dice_per_case", "Dice/c"),
    ("lesion_dice", "LesDice"),
    ("lesion_precision", "Prec>.5"),
    ("lesion_precision_greater_zero", "Prec>0"),
    ("lesion_recall", "Rec>.5"),
    ("lesion_recall_greater_zero", "Rec>0"),
]
print("\n>>> [PURE FROM-SCRATCH CROSS-CENTER LOCO OOD LEADERBOARD (EGYPT 60 -> CHINA 20)]:")
print("| # | Run | " + " | ".join(h for _, h in cols) + " | Mean6 | MeanRank |")
print("| ---: | :--- | " + " | ".join("---:" for _ in cols) + " | ---: | ---: |")
for i, (k, v) in enumerate(ranked.items(), 1):
    m6 = sum(v[c] for c, _ in cols) / 6.0
    print(f"| {i} | `{k}` | " + " | ".join(f"{v[c]:.4f}" for c, _ in cols) + f" | {m6:.4f} | {v['mean_rank']:.3f} |")
PY

echo "========== [LOCO_M5L_mw COMPLETE] $(date -u '+%Y-%m-%d %H:%M:%S UTC') =========="
sleep 60
