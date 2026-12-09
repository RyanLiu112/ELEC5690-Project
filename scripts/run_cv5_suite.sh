#!/usr/bin/env bash
# Full 80-case 5-Fold CV suite for flagship models (GPU-FIRST architecture!).
#
# CRITICAL: Keeps all 4xB40 GPUs at 90-100% continuously (immune to Merlin's idle-GPU
# auto-killer!) by immediately advancing the GPUs to the next model's 4 folds while a
# serialized `flock` background CPU worker (`nice -n 10`, WORKERS=8 on spare cores out
# of 120 CPUs) runs 80-case `05_eval_and_calibrate.sh`, `LiverGate 10mm`, `ENS_OOF_*`,
# `eval_cc_reranker.py`, paired bootstrap 95% CI / Wilcoxon tests, and `CV5_SUMMARY.md`!
#
# Usage:
#   bash scripts/run_cv5_suite.sh M3 B1 M5_ResEncL_raw_b025 M5_ResEncL_b05
set -euo pipefail

MODELS=("$@")
if (( ${#MODELS[@]} == 0 )); then
  MODELS=(M3 B1 M5_ResEncL_raw_b025 M5_ResEncL_b05)
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "$SCRIPT_DIR/merlin_bootstrap.sh"

GT501="$nnUNet_raw/Dataset501_TriALS_Venous/labelsTr"
CT501="$nnUNet_raw/Dataset501_TriALS_Venous/imagesTr"
SPLITS="$REPO_ROOT/artifacts/splits_5fold.json"
LIVER_DIR="$TRIALS_WORK_DIR/liver_masks_fast"
LOG_DIR="$TRIALS_WORK_DIR/logs"
mkdir -p "$LOG_DIR"
LOCK_FILE="/tmp/cv5_cpu_eval_$$.lock"
rm -f "$LOCK_FILE"

maybe_liver_gate_80() {
  local tag="$1" pdir="$2"
  [[ -d "$pdir" ]] || return 0
  (( $(ls -1 "$LIVER_DIR"/TriALS-*.nii.gz 2>/dev/null | wc -l || true) >= 80 )) || return 0
  local od="$TRIALS_WORK_DIR/eval/GATE10_${tag}"
  [[ -f "$od/official/metrics.csv" ]] && return 0
  python "$REPO_ROOT/scripts/eval_liver_gate.py" \
    --mode gate --splits-json "$SPLITS" \
    --gt-dir "$GT501" --liver-dir "$LIVER_DIR" --pred-dir "$pdir" \
    --dilate-mm 10.0 --out-dir "$od" || true
}

run_oof_ens() {
  local fusion="$1"; shift
  local name="$1"; shift
  local dirs=()
  for m in "$@"; do
    local pd="$TRIALS_WORK_DIR/eval/$m/oof_probs"
    if [[ ! -d "$pd" ]] || (( $(ls -1 "$pd"/*.npz 2>/dev/null | wc -l) < 80 )); then
      return 0
    fi
    dirs+=("$pd")
  done
  local out="$TRIALS_WORK_DIR/eval/ENS_OOF_${name}"
  if [[ ! -f "$out/official_argmax/metrics.csv" ]]; then
    echo "[OOF-ENS $name ($fusion)] Fusing 80 cases across $* ..."
    python "$REPO_ROOT/scripts/eval_ensemble.py" \
      --prob-dirs "${dirs[@]}" \
      --fusion "$fusion" \
      --splits-json "$SPLITS" \
      --gt-dir "$GT501" \
      --out-dir "$out" \
      --save-probs \
      --workers 8 || true
  fi
  for preset in v2 v3; do
    if [[ -d "$out/probs_fused" && ! -f "$out/calibrated_${preset}/nested_oof_official_metrics/metrics.csv" ]]; then
      echo "[OOF-ENS $name ($fusion)] Nested 5-Fold CV Hysteresis ($preset, 80 cases)..."
      python -m trials_g02.postprocess.calibrate \
        --splits "$SPLITS" \
        --grid-preset "$preset" \
        --workers 8 \
        --prob-dir "$out/probs_fused" \
        --gt-dir "$GT501" \
        --out-dir "$out/calibrated_${preset}" || true
      python -m trials_g02.eval.diagnostics \
        --splits-json "$SPLITS" \
        --pred-dir "$out/calibrated_${preset}/nested_oof_predictions" \
        --gt-dir "$GT501" \
        --out-dir "$out/diagnostics_calibrated_${preset}" || true
    fi
  done
  maybe_liver_gate_80 "ENS_${name}_v3" "$out/calibrated_v3/nested_oof_predictions"
}

run_stats() {
  local ref="$TRIALS_WORK_DIR/eval/B1/official_raw"
  [[ -f "$ref/per_case_metrics.csv" ]] || return 0
  local cands=() names=()
  while IFS= read -r mcsv; do
    [[ -f "$mcsv" ]] || continue
    local d; d="$(dirname "$mcsv")"
    [[ "$d" == "$ref" ]] && continue
    local rel="${d#$TRIALS_WORK_DIR/eval/}"
    names+=("$rel")
    cands+=("$d")
  done < <(find "$TRIALS_WORK_DIR/eval" -name per_case_metrics.csv | sort)
  if (( ${#cands[@]} > 0 )); then
    python "$REPO_ROOT/scripts/eval_oof_compare.py" \
      --ref "$ref" --ref-name "B1_raw_80oof" \
      --cands "${cands[@]}" --cand-names "${names[@]}" \
      --out-json "$TRIALS_WORK_DIR/eval/paired_stats_vs_B1raw.json" || true
  fi
}

run_cpu_eval_for_model() {
  local m="$1"
  local lf="$LOG_DIR/cv5_cpueval_${m}_$(date -u '+%Y%m%d_%H%M%S').log"
  (
    exec 9>"$LOCK_FILE"
    flock 9
    echo "========== [BG-CPU-EVAL START | $m | $(date -u '+%H:%M:%S UTC')] =========="
    WORKERS=8 nice -n 10 bash "$REPO_ROOT/scripts/05_eval_and_calibrate.sh" "$m" || true
    maybe_liver_gate_80 "${m}_v3" "$TRIALS_WORK_DIR/eval/$m/calibrated_v3/nested_oof_predictions"

    run_oof_ens arith  "B1_M3"                    B1 M3
    run_oof_ens hybrid "B1_M3_hybrid"             B1 M3
    run_oof_ens arith  "M5Lrawb025_M3"            M5_ResEncL_raw_b025 M3
    run_oof_ens hybrid "M5Lrawb025_M3_hybrid"     M5_ResEncL_raw_b025 M3
    run_oof_ens arith  "M5Lrawb025_M5Lb05"        M5_ResEncL_raw_b025 M5_ResEncL_b05
    run_oof_ens hybrid "M5Lrawb025_M5Lb05_hybrid" M5_ResEncL_raw_b025 M5_ResEncL_b05
    run_oof_ens arith  "M5Lrawb025_M5Lb05_M3"        M5_ResEncL_raw_b025 M5_ResEncL_b05 M3
    run_oof_ens hybrid "M5Lrawb025_M5Lb05_M3_hybrid" M5_ResEncL_raw_b025 M5_ResEncL_b05 M3
    run_oof_ens arith  "B2L_M3"                   B2_ResEncL M3
    run_oof_ens arith  "B2L_M5Lrawb025_M5Lb05_M3" B2_ResEncL M5_ResEncL_raw_b025 M5_ResEncL_b05 M3
    run_oof_ens hybrid "B2L_M5Lrawb025_M5Lb05_M3_hybrid" B2_ResEncL M5_ResEncL_raw_b025 M5_ResEncL_b05 M3

    run_stats
    python "$REPO_ROOT/scripts/summarize_results.py" \
      --work-dir "$TRIALS_WORK_DIR" \
      --out "$TRIALS_WORK_DIR/CV5_SUMMARY.md" || true
    echo "========== [BG-CPU-EVAL DONE | $m | $(date -u '+%H:%M:%S UTC')] =========="
  ) >"$lf" 2>&1 &
  BG_PIDS+=("$!")
  BG_LOGS+=("$lf")
  BG_TAGS+=("$m")
  echo "[CV5 SUITE] Queued background CPU eval for $m (pid=$!, log=$lf) — advancing 4xB40 GPUs immediately!"
}

all_folds_validated() {
  local exp="$1"
  read -r ds_name plans cfg trainer < <(
    python -c "import json; d=json.load(open('$REPO_ROOT/configs/experiments.json'))['experiments']['$exp']; print(d['dataset_name'], d['plans'], d['config'], d['trainer'])"
  )
  local mdir="$nnUNet_results/$ds_name/${trainer}__${plans}__${cfg}"
  for fold in 0 1 2 3 4; do
    [[ -f "$mdir/fold_${fold}/validation/summary.json" ]] || return 1
  done
  return 0
}

BG_PIDS=()
BG_LOGS=()
BG_TAGS=()

for m in "${MODELS[@]}"; do
  echo "=================================================================="
  echo "  [CV5 SUITE | GPU-FIRST] Model: $m ($(date -u '+%H:%M:%S UTC'))"
  echo "=================================================================="
  if all_folds_validated "$m"; then
    echo "[CV5 SUITE] All 5 folds already validated for $m — skipping GPU phase, queueing CPU eval in background!"
  else
    bash "$SCRIPT_DIR/run_4gpu_stage.sh" cv5_train_only "$m"
  fi
  run_cpu_eval_for_model "$m"
  # Print compact status of any finished background CPU evals right into main stdout!
  for i in "${!BG_TAGS[@]}"; do
    if ! kill -0 "${BG_PIDS[$i]}" 2>/dev/null; then
      echo "--- [BG-CPU-EVAL SUMMARY: ${BG_TAGS[$i]}] ---"
      grep -E "lesion_dice_per_case|nested_cv_oof_metrics|\[LiverGate|\[OOF-ENS|\[BG-CPU-EVAL|B1_raw_80oof|p_wilcoxon" "${BG_LOGS[$i]}" 2>/dev/null | tail -n 30 || true
    fi
  done
done

echo "========== [CV5 SUITE] All GPU training DONE! Waiting on pending background CPU evals... =========="
for i in "${!BG_PIDS[@]}"; do
  wait "${BG_PIDS[$i]}" || true
  echo "=== [FINAL BG-CPU-EVAL OUTPUT: ${BG_TAGS[$i]}] ==="
  grep -E "lesion_dice|\[LiverGate|\[OOF-ENS|\[Reranker|\[BG-CPU-EVAL|p_wilcoxon|CV5_SUMMARY" "${BG_LOGS[$i]}" 2>/dev/null | tail -n 50 || true
done

if [[ -f "$TRIALS_WORK_DIR/eval/paired_stats_vs_B1raw.json" ]]; then
  echo "=== [PAIRED STATS VS B1_raw_80oof] ==="
  cat "$TRIALS_WORK_DIR/eval/paired_stats_vs_B1raw.json"
fi
echo "========== [CV5 SUITE COMPLETE] $(date -u '+%Y-%m-%d %H:%M:%S UTC') =========="
