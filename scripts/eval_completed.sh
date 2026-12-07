#!/usr/bin/env bash
# Fast parallel evaluation of all completed Fold-0 ablation & LOCO OOD runs using
# unmodified official TriALS evaluate.py (+ stratified diagnostics + leak-free inner-CV
# 3D Hysteresis calibration + cross-representation probability ensembles).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "$SCRIPT_DIR/merlin_bootstrap.sh"

eval_one_fold0() {
  local exp="$1"
  read -r ds_name plans cfg trainer < <(
    python -c "
import json
d = json.load(open('$REPO_ROOT/configs/experiments.json'))['experiments']['$exp']
print(d['dataset_name'], d['plans'], d['config'], d['trainer'])
"
  )
  local val_dir="$nnUNet_results/$ds_name/${trainer}__${plans}__${cfg}/fold_0/validation"
  if [[ ! -f "$val_dir/summary.json" ]]; then
    echo "[Eval] Skipping $exp Fold 0 (no $val_dir/summary.json)"
    return 0
  fi
  local out_base="$TRIALS_WORK_DIR/eval_ablation/${exp}_fold0"
  if [[ ! -f "$out_base/official/metrics.csv" ]]; then
    echo "[Eval] Official 6-metric eval: $exp (Fold 0)..."
    python -m trials_g02.eval.official_eval \
      --splits-json "$REPO_ROOT/artifacts/splits_5fold.json" \
      --fold 0 \
      --pred-dir "$val_dir" \
      --gt-dir "$nnUNet_raw/$ds_name/labelsTr" \
      --metrics-dir "$out_base/official"
  fi
  if [[ ! -f "$out_base/diagnostics/diagnostics_summary.json" ]]; then
    echo "[Eval] Stratified diagnostics: $exp (Fold 0)..."
    python -m trials_g02.eval.diagnostics \
      --splits-json "$REPO_ROOT/artifacts/splits_5fold.json" \
      --fold 0 \
      --pred-dir "$val_dir" \
      --gt-dir "$nnUNet_raw/$ds_name/labelsTr" \
      --out-dir "$out_base/diagnostics"
  fi
  if [[ ! -f "$out_base/hysteresis_innercv/nested_oof_official_metrics/metrics.csv" ]]; then
    if ls "$val_dir"/*.npz >/dev/null 2>&1; then
      echo "[Eval] Inner 4-fold CV 3D Hysteresis calibration: $exp (Fold 0)..."
      python -m trials_g02.postprocess.calibrate \
        --splits "$REPO_ROOT/artifacts/splits_5fold.json" \
        --fold 0 \
        --inner-k 4 \
        --workers 4 \
        --prob-dir "$val_dir" \
        --gt-dir "$nnUNet_raw/$ds_name/labelsTr" \
        --out-dir "$out_base/hysteresis_innercv"
    fi
  fi
}

eval_one_loco() {
  local exp="$1"
  read -r ds_name plans cfg trainer < <(
    python -c "
import json
d = json.load(open('$REPO_ROOT/configs/experiments.json'))['experiments']['$exp']
print(d['dataset_name'], d['plans'], d['config'], d['trainer'])
"
  )
  local val_dir="$TRIALS_WORK_DIR/nnUNet_results_loco/$ds_name/${trainer}__${plans}__${cfg}/fold_0/validation"
  if [[ ! -f "$val_dir/summary.json" ]]; then
    echo "[Eval] Skipping LOCO $exp (no $val_dir/summary.json)"
    return 0
  fi
  local out_dir="$TRIALS_WORK_DIR/eval_loco/$exp"
  if [[ ! -f "$out_dir/metrics.csv" ]]; then
    echo "[Eval] Official 6-metric eval: LOCO $exp (Egypt 60 -> China 20)..."
    python -m trials_g02.eval.official_eval \
      --splits-json "$REPO_ROOT/artifacts/splits_loco_egypt2china.json" \
      --fold 0 \
      --pred-dir "$val_dir" \
      --gt-dir "$nnUNet_raw/$ds_name/labelsTr" \
      --metrics-dir "$out_dir"
  fi
  if [[ ! -f "$TRIALS_WORK_DIR/eval_loco/${exp}_diag/diagnostics_summary.json" ]]; then
    python -m trials_g02.eval.diagnostics \
      --splits-json "$REPO_ROOT/artifacts/splits_loco_egypt2china.json" \
      --fold 0 \
      --pred-dir "$val_dir" \
      --gt-dir "$nnUNet_raw/$ds_name/labelsTr" \
      --out-dir "$TRIALS_WORK_DIR/eval_loco/${exp}_diag"
  fi
}

echo "========== [EVAL ALL COMPLETED MODELS IN PARALLEL (up to 6 workers)] =========="
pids=()
for exp in B0 B1 M1 M2a M2b M3 M3_light M3_strong M3_raw B2_ResEncL M5_ResEncL; do
  eval_one_fold0 "$exp" &
  pids+=("$!")
  if (( ${#pids[@]} >= 6 )); then
    wait "${pids[0]}" || true
    pids=("${pids[@]:1}")
  fi
done
for exp in B1 M3 M2a M2b M3_light; do
  eval_one_loco "$exp" &
  pids+=("$!")
done
for pid in "${pids[@]}"; do
  wait "$pid" || true
done

# Print nnU-Net summary.json dice per completed model too
python - <<'PY'
import json, os
from pathlib import Path
work = Path(os.environ["TRIALS_WORK_DIR"])
print("\n=== nnU-Net summary.json foreground Mean Dice ===")
for sj in sorted(work.glob("nnUNet_results*/Dataset*/**/validation/summary.json")):
    d = json.loads(sj.read_text())
    fg = d.get("foreground_mean", {}).get("Dice", None)
    rel = sj.relative_to(work)
    print(f"  {rel}: fg_Dice={fg:.4f}" if fg is not None else f"  {rel}: {fg}")
PY

echo "========== [EVALUATING KEY FOLD-0 ENSEMBLES] =========="
p_dir() {
  local exp="$1"
  python -c "
import json, os
d = json.load(open('$REPO_ROOT/configs/experiments.json'))['experiments']['$exp']
print(os.path.join(os.environ['nnUNet_results'], d['dataset_name'], f\"{d['trainer']}__{d['plans']}__{d['config']}\", 'fold_0', 'validation'))
"
}
GT501="$nnUNet_raw/Dataset501_TriALS_Venous/labelsTr"

run_ens() {
  local name="$1"; shift
  local dirs=()
  for e in "$@"; do
    local pd; pd="$(p_dir "$e")"
    if [[ ! -f "$pd/summary.json" ]]; then
      echo "[Ensemble $name] Missing $e; skipping."
      return 0
    fi
    dirs+=("$pd")
  done
  local out="$TRIALS_WORK_DIR/eval_ablation/ENS_${name}_fold0"
  if [[ ! -f "$out/official_argmax/metrics.csv" ]]; then
    echo "[Ensemble $name] Evaluating ${dirs[*]} ..."
    python "$REPO_ROOT/scripts/eval_ensemble.py" \
      --prob-dirs "${dirs[@]}" \
      --splits-json "$REPO_ROOT/artifacts/splits_5fold.json" \
      --fold 0 \
      --gt-dir "$GT501" \
      --out-dir "$out" \
      --calibrate \
      --workers 8 || true
  fi
}

run_ens "B1_M2a" B1 M2a
run_ens "B1_M2b" B1 M2b
run_ens "B1_M3" B1 M3
run_ens "B1_M2a_M3" B1 M2a M3
run_ens "B0_B1_M2a_M2b_M3" B0 B1 M2a M2b M3

echo "========== [FULL RANKED SUMMARY] =========="
python "$REPO_ROOT/scripts/summarize_results.py" --work-dir "$TRIALS_WORK_DIR"
