#!/usr/bin/env bash
# Full 80-case 5-Fold CV suite for flagship models + 80-case pooled OOF ensembles
# (arith & hybrid, Nested 5-Fold CV Hysteresis v2 & v3) + optional 80-case LiverGate 10mm +
# paired patient-level bootstrap 95% CI & Wilcoxon signed-rank tests.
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
SPLITS="$REPO_ROOT/artifacts/splits_5fold.json"
LIVER_DIR="$TRIALS_WORK_DIR/liver_masks_fast"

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

for m in "${MODELS[@]}"; do
  echo "=================================================================="
  echo "  [CV5 SUITE] Starting 5-Fold CV (80 cases) for: $m"
  echo "=================================================================="
  bash "$SCRIPT_DIR/run_4gpu_stage.sh" cv5 "$m"
  maybe_liver_gate_80 "${m}_v3" "$TRIALS_WORK_DIR/eval/$m/calibrated_v3/nested_oof_predictions"

  # Incremental OOF ensembles after each model completes (always persisted!)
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
done

echo "========== [CV5 SUITE COMPLETE] $(date -u '+%Y-%m-%d %H:%M:%S UTC') =========="
