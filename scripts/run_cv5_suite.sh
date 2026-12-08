#!/usr/bin/env bash
# Full 80-case 5-Fold CV suite for Track A flagship models (M3, B1, B2_ResEncL) +
# 80-case pooled OOF multi-model ensembles (arith & hybrid, Nested 5-Fold CV Hyst v2 & v3) +
# paired patient-level bootstrap 95% CI & Wilcoxon signed-rank tests.
#
# Usage:
#   bash scripts/run_cv5_suite.sh M3 B1 B2_ResEncL
set -euo pipefail

MODELS=("$@")
if (( ${#MODELS[@]} == 0 )); then
  MODELS=(M3 B1 B2_ResEncL)
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "$SCRIPT_DIR/merlin_bootstrap.sh"

GT501="$nnUNet_raw/Dataset501_TriALS_Venous/labelsTr"
SPLITS="$REPO_ROOT/artifacts/splits_5fold.json"

run_oof_ens() {
  local fusion="$1"; shift
  local name="$1"; shift
  local dirs=()
  for m in "$@"; do
    local pd="$TRIALS_WORK_DIR/eval/$m/oof_probs"
    if [[ ! -d "$pd" ]] || (( $(ls -1 "$pd"/*.npz 2>/dev/null | wc -l) < 80 )); then
      echo "[OOF-ENS $name] Missing 80 OOF .npz for $m; skipping."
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
      --workers 16 || true
  fi
  for preset in v2 v3; do
    if [[ -d "$out/probs_fused" && ! -f "$out/calibrated_${preset}/nested_oof_official_metrics/metrics.csv" ]]; then
      echo "[OOF-ENS $name ($fusion)] Nested 5-Fold CV Hysteresis ($preset, 80 cases)..."
      python -m trials_g02.postprocess.calibrate \
        --splits "$SPLITS" \
        --grid-preset "$preset" \
        --workers 16 \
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
}

for m in "${MODELS[@]}"; do
  echo "=================================================================="
  echo "  [CV5 SUITE] Starting 5-Fold CV (80 cases) for: $m"
  echo "=================================================================="
  bash "$SCRIPT_DIR/run_4gpu_stage.sh" cv5 "$m"

  # Incremental OOF ensembles after each model finishes (so partial results are always saved!)
  run_oof_ens arith  "B1_M3"        B1 M3
  run_oof_ens hybrid "B1_M3_hybrid" B1 M3
  run_oof_ens arith  "B2L_M3"        B2_ResEncL M3
  run_oof_ens hybrid "B2L_M3_hybrid" B2_ResEncL M3
  run_oof_ens arith  "B1_B2L_M3"        B1 B2_ResEncL M3
  run_oof_ens hybrid "B1_B2L_M3_hybrid" B1 B2_ResEncL M3
done

echo "========== [PAIRED 80-CASE BOOTSTRAP 95% CI & WILCOXON TESTS] =========="
if [[ -f "$TRIALS_WORK_DIR/eval/B1/official_raw/per_case_metrics.csv" ]]; then
  cands=()
  names=()
  for pair in \
    "B1_v2:$TRIALS_WORK_DIR/eval/B1/calibrated_v2/nested_oof_official_metrics" \
    "B1_v3:$TRIALS_WORK_DIR/eval/B1/calibrated_v3/nested_oof_official_metrics" \
    "M3_raw:$TRIALS_WORK_DIR/eval/M3/official_raw" \
    "M3_v2:$TRIALS_WORK_DIR/eval/M3/calibrated_v2/nested_oof_official_metrics" \
    "M3_v3:$TRIALS_WORK_DIR/eval/M3/calibrated_v3/nested_oof_official_metrics" \
    "B2L_raw:$TRIALS_WORK_DIR/eval/B2_ResEncL/official_raw" \
    "B2L_v2:$TRIALS_WORK_DIR/eval/B2_ResEncL/calibrated_v2/nested_oof_official_metrics" \
    "B2L_v3:$TRIALS_WORK_DIR/eval/B2_ResEncL/calibrated_v3/nested_oof_official_metrics" \
    "ENS_B1_M3_v2:$TRIALS_WORK_DIR/eval/ENS_OOF_B1_M3/calibrated_v2/nested_oof_official_metrics" \
    "ENS_B1_M3_v3:$TRIALS_WORK_DIR/eval/ENS_OOF_B1_M3/calibrated_v3/nested_oof_official_metrics" \
    "ENS_B2L_M3_v3:$TRIALS_WORK_DIR/eval/ENS_OOF_B2L_M3/calibrated_v3/nested_oof_official_metrics" \
    "ENS_B2L_M3_hyb_v3:$TRIALS_WORK_DIR/eval/ENS_OOF_B2L_M3_hybrid/calibrated_v3/nested_oof_official_metrics" \
    "ENS_B1_B2L_M3_v3:$TRIALS_WORK_DIR/eval/ENS_OOF_B1_B2L_M3/calibrated_v3/nested_oof_official_metrics" \
    "ENS_B1_B2L_M3_hyb_v3:$TRIALS_WORK_DIR/eval/ENS_OOF_B1_B2L_M3_hybrid/calibrated_v3/nested_oof_official_metrics"; do
    lbl="${pair%%:*}"
    pth="${pair#*:}"
    if [[ -f "$pth/per_case_metrics.csv" ]]; then
      names+=("$lbl")
      cands+=("$pth")
    fi
  done
  if (( ${#cands[@]} > 0 )); then
    python "$REPO_ROOT/scripts/eval_oof_compare.py" \
      --ref "$TRIALS_WORK_DIR/eval/B1/official_raw" \
      --ref-name "B1_raw_80oof" \
      --cands "${cands[@]}" \
      --cand-names "${names[@]}" \
      --out-json "$TRIALS_WORK_DIR/eval/paired_stats_vs_B1raw.json" || true
  fi
fi

python "$REPO_ROOT/scripts/summarize_results.py" \
  --work-dir "$TRIALS_WORK_DIR" \
  --out "$TRIALS_WORK_DIR/CV5_SUMMARY.md" || true

echo "========== [CV5 SUITE COMPLETE] $(date -u '+%Y-%m-%d %H:%M:%S UTC') =========="
