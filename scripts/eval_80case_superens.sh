#!/usr/bin/env bash
# Full 80-Case 5-Fold Cross-Paradigm OOF Evaluator (Track A + Track B SSL + Liver-ROI).
#
# Idempotent and safe to call from any background spare-CPU worker or final CPU/GPU pass.
# Uses `/opt/trials_venv/bin/python` (numpy 1.26.4 + medpy 0.5.2) and unmodified
# `vendor/trials_eval/evaluate.py`.
#
# Execution order (FAST tables FIRST, slow L2 CC Rerankers LAST!):
#   1. Cross-Center LOCO OOD Dataset509 (Egypt 60 -> China 20, raw + zero-shot Hyst v2/v3 + Gate10)
#   2. Pool & evaluate ALL completed 5-fold Track-A & Track-B (SSL / Liver-ROI) models
#      (official raw + nested 5-fold Hyst v2/v3 + LiverGate 10mm)
#   3. Build & evaluate 80-case Track-A, Track-B, and Cross-Paradigm Super-Ensembles
#   4. Compute Paired Bootstrap 95% CI & Wilcoxon p-values vs B1 raw + write & print
#      SUPERENS_SUMMARY.md (Fold 0) and OOF80_GRAND_SUMMARY.md (80 cases)
#   5. Run leak-free 80-case L2 CC FP Rerankers (incl. ensemble consensus + HU + liver)
#      and re-print updated OOF80_GRAND_SUMMARY.md + paired_stats_vs_B1raw.json!
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
export REPO_ROOT
export TRIALS_BN_ROOT="${TRIALS_BN_ROOT:-/mnt/bn/videocut-dreamina/lrz}"
export TRIALS_WORK_DIR="${TRIALS_WORK_DIR:-/mnt/bn/videocut-dreamina/lrz/ELEC5690-Project/work}"
export nnUNet_raw="$TRIALS_WORK_DIR/nnUNet_raw"
export nnUNet_preprocessed="$TRIALS_WORK_DIR/nnUNet_preprocessed"
export nnUNet_results="$TRIALS_WORK_DIR/nnUNet_results"
export PYTHONPATH="$REPO_ROOT/src:${PYTHONPATH:-}"
export MPLCONFIGDIR="/tmp/matplotlib"
mkdir -p "$MPLCONFIGDIR"

EVAL_PY="/opt/trials_venv/bin/python"
[[ -x "$EVAL_PY" ]] || EVAL_PY="$(command -v python3)"
EW="${EVAL_WORKERS:-8}"
RUN_RERANKER="${RUN_RERANKER:-1}"
SINGLE_PRESETS="${SINGLE_PRESETS:-v2 v3}"
ENSEMBLE_PRESETS="${ENSEMBLE_PRESETS:-v3}"
FAST_CORE_ONLY="${FAST_CORE_ONLY:-0}"

GT501="$nnUNet_raw/Dataset501_TriALS_Venous/labelsTr"
CT501="$nnUNet_raw/Dataset501_TriALS_Venous/imagesTr"
SPLITS="$REPO_ROOT/artifacts/splits_5fold.json"
SPLITS_LOCO="$REPO_ROOT/artifacts/splits_loco_egypt2china.json"
LIVER_DIR="$TRIALS_WORK_DIR/liver_masks_fast"
RES_A="$TRIALS_WORK_DIR/nnUNet_results"
RES_SSL="$TRIALS_WORK_DIR/nnUNet_results_ssl"

have_liver=0
(( $(ls -1 "$LIVER_DIR"/TriALS-*.nii.gz 2>/dev/null | wc -l || true) >= 80 )) && have_liver=1

echo "========== [EVAL 80-CASE GRAND OOF START] $(date -u '+%Y-%m-%d %H:%M:%S UTC') | EW=$EW | liver=$have_liver =========="

find_cfg() {
  local root="$1" ds_glob="$2" tr="$3" pl_glob="$4"
  # IMPORTANT: keep ds_glob and pl_glob UNQUOTED so wildcards expand cleanly!
  ls -d "$root"/$ds_glob/${tr}__${pl_glob}__3d_fullres 2>/dev/null | head -n 1 || true
}

# ------------------------------------------------------------------
# 1. Cross-Center LOCO OOD Dataset509 (Egypt 60 -> China 20, venous)
# ------------------------------------------------------------------
sj509="$(ls "$RES_SSL"/Dataset509_TriALS_LiverRaw_LOCO_SSL/*/fold_0/validation/summary.json 2>/dev/null | head -n 1 || true)"
if [[ -n "$sj509" ]]; then
  unc509="$TRIALS_WORK_DIR/eval_loco/SSL509_CNN_Blob025_uncropped"
  ob509="$TRIALS_WORK_DIR/eval_loco/SSL509_CNN_Blob025"
  bb509="$nnUNet_raw/Dataset509_TriALS_LiverRaw_LOCO_SSL/liver_bboxes.json"
  [[ -f "$bb509" ]] || bb509="$nnUNet_raw/Dataset507_TriALS_LiverRaw_SSL/liver_bboxes.json"
  if [[ ! -f "$unc509/summary.json" ]]; then
    echo "[LOCO 509 SSL] Uncropping 20 China OOD predictions to native grid..."
    "$EVAL_PY" "$REPO_ROOT/scripts/uncrop_predictions.py" \
      --src-dir "$(dirname "$sj509")" --bbox-json "$bb509" \
      --native-gt-dir "$GT501" --out-dir "$unc509" || true
  fi
  if [[ -f "$unc509/summary.json" && ! -f "$ob509/official/metrics.csv" ]]; then
    "$EVAL_PY" -m trials_g02.eval.official_eval --splits-json "$SPLITS_LOCO" --fold 0 \
      --pred-dir "$unc509" --gt-dir "$GT501" --metrics-dir "$ob509/official" || true
    "$EVAL_PY" -m trials_g02.eval.diagnostics --splits-json "$SPLITS_LOCO" --fold 0 \
      --pred-dir "$unc509" --gt-dir "$GT501" --out-dir "$ob509/diagnostics" || true
  fi
  if (( have_liver == 1 )) && [[ -f "$unc509/summary.json" && ! -f "$ob509/gate10_raw/official/metrics.csv" ]]; then
    "$EVAL_PY" "$REPO_ROOT/scripts/eval_liver_gate.py" --mode gate --splits-json "$SPLITS_LOCO" --fold 0 \
      --gt-dir "$GT501" --liver-dir "$LIVER_DIR" --pred-dir "$unc509" \
      --dilate-mm 10.0 --out-dir "$ob509/gate10_raw" || true
  fi
  # Zero-shot Egypt->China Hysteresis transfer (calibrates strictly on Egypt Fold-0 SSL507!)
  src_ssl507_f0="$TRIALS_WORK_DIR/eval/SSL507_CNN_Blob025/uncropped_fold_0"
  [[ -d "$src_ssl507_f0" ]] || src_ssl507_f0="$(ls -d "$TRIALS_WORK_DIR"/eval_ssl/uncropped/DS507__PretrainedTrainer_TriALS_Blob025_250ep* 2>/dev/null | head -n 1 || true)"
  if [[ -n "$src_ssl507_f0" && -d "$src_ssl507_f0" && -f "$unc509/summary.json" ]]; then
    for preset in v2 v3; do
      tdir="$ob509/zeroshot_hyst_${preset}"
      if [[ ! -f "$tdir/metrics.csv" ]]; then
        echo "[LOCO 509 SSL] Zero-shot Egypt->China Hysteresis ($preset) transfer..."
        "$EVAL_PY" "$REPO_ROOT/scripts/eval_loco_transfer.py" \
          --source-prob-dir "$src_ssl507_f0" --loco-prob-dir "$unc509" \
          --splits-5fold "$SPLITS" --splits-loco "$SPLITS_LOCO" \
          --gt-dir "$GT501" --grid-preset "$preset" --workers "$EW" --out-dir "$tdir" || true
      fi
      if (( have_liver == 1 )) && [[ -d "$tdir/preds" && ! -f "$ob509/gate10_${preset}/official/metrics.csv" ]]; then
        "$EVAL_PY" "$REPO_ROOT/scripts/eval_liver_gate.py" --mode gate --splits-json "$SPLITS_LOCO" --fold 0 \
          --gt-dir "$GT501" --liver-dir "$LIVER_DIR" --pred-dir "$tdir/preds" \
          --dilate-mm 10.0 --out-dir "$ob509/gate10_${preset}" || true
      fi
    done
  fi
  for lbl_csv in \
    "RAW:$ob509/official/metrics.csv" \
    "GATE10_RAW:$ob509/gate10_raw/official/metrics.csv" \
    "ZEROSHOT_V2:$ob509/zeroshot_hyst_v2/metrics.csv" \
    "ZEROSHOT_V2_GATE10:$ob509/gate10_v2/official/metrics.csv" \
    "ZEROSHOT_V3:$ob509/zeroshot_hyst_v3/metrics.csv" \
    "ZEROSHOT_V3_GATE10:$ob509/gate10_v3/official/metrics.csv"; do
    lbl="${lbl_csv%%:*}"; fp="${lbl_csv#*:}"
    if [[ -f "$fp" ]]; then
      echo ">>> [LOCO 509 SSL | $lbl] $fp:"
      cat "$fp"
    fi
  done
fi

# Also run matching zero-shot Hyst v3 + Gate10 for LOCO B1 and LOCO M3 (apples-to-apples!)
for loco_spec in \
  "LOCO_B1:$RES_A/Dataset502_TriALS_Venous_MW/nnUNetTrainer_TriALS_250ep__nnUNetPlans__3d_fullres/fold_0/validation:$RES_A/Dataset512_TriALS_Venous_MW_LOCO/nnUNetTrainer_TriALS_250ep__nnUNetPlans__3d_fullres/fold_0/validation" \
  "LOCO_M3:$RES_A/Dataset502_TriALS_Venous_MW/nnUNetTrainer_TriALS_InstVolBlob_250ep__nnUNetResEncUNetMPlans__3d_fullres/fold_0/validation:$RES_A/Dataset512_TriALS_Venous_MW_LOCO/nnUNetTrainer_TriALS_InstVolBlob_250ep__nnUNetResEncUNetMPlans__3d_fullres/fold_0/validation"; do
  IFS=':' read -r ltag lsrc lloco <<< "$loco_spec"
  if [[ -f "$lsrc/summary.json" && -f "$lloco/summary.json" ]]; then
    lob="$TRIALS_WORK_DIR/eval_loco/$ltag"
    tdir="$lob/zeroshot_hyst_v3"
    if [[ ! -f "$tdir/metrics.csv" ]]; then
      echo "[$ltag] Zero-shot Egypt->China Hysteresis (v3) transfer..."
      "$EVAL_PY" "$REPO_ROOT/scripts/eval_loco_transfer.py" \
        --source-prob-dir "$lsrc" --loco-prob-dir "$lloco" \
        --splits-5fold "$SPLITS" --splits-loco "$SPLITS_LOCO" \
        --gt-dir "$GT501" --grid-preset v3 --workers "$EW" --out-dir "$tdir" || true
    fi
    if (( have_liver == 1 )) && [[ -d "$tdir/preds" && ! -f "$lob/gate10_v3/official/metrics.csv" ]]; then
      "$EVAL_PY" "$REPO_ROOT/scripts/eval_liver_gate.py" --mode gate --splits-json "$SPLITS_LOCO" --fold 0 \
        --gt-dir "$GT501" --liver-dir "$LIVER_DIR" --pred-dir "$tdir/preds" \
        --dilate-mm 10.0 --out-dir "$lob/gate10_v3" || true
    fi
    for sub in "ZEROSHOT_V3:$tdir/metrics.csv" "ZEROSHOT_V3_GATE10:$lob/gate10_v3/official/metrics.csv"; do
      lbl="${sub%%:*}"; fp="${sub#*:}"
      [[ -f "$fp" ]] && echo ">>> [$ltag | $lbl] $fp:" && cat "$fp"
    done
  fi
done

# ------------------------------------------------------------------
# 2. Pool & evaluate ALL completed 5-fold Track-A & Track-B models (FAST!)
# ------------------------------------------------------------------
# 2A) Track-A CV5 models (ensure M5_ResEncL_b05 etc. are pooled & calibrated)
for tag in B1 M3 M5_ResEncL_raw_b025 M5_ResEncL_b05; do
  od="$TRIALS_WORK_DIR/eval/$tag"
  if [[ ! -f "$od/calibrated_v3/nested_oof_official_metrics/metrics.csv" ]]; then
    echo "[80-OOF TrackA $tag] Running 05_eval_and_calibrate.sh..."
    WORKERS="$EW" bash "$REPO_ROOT/scripts/05_eval_and_calibrate.sh" "$tag" || true
  fi
  if (( have_liver == 1 )); then
    gdir="$TRIALS_WORK_DIR/eval/GATE10_${tag}_v3"
    if [[ -d "$od/calibrated_v3/nested_oof_predictions" && ! -f "$gdir/official/metrics.csv" ]]; then
      "$EVAL_PY" "$REPO_ROOT/scripts/eval_liver_gate.py" --mode gate --splits-json "$SPLITS" \
        --gt-dir "$GT501" --liver-dir "$LIVER_DIR" \
        --pred-dir "$od/calibrated_v3/nested_oof_predictions" \
        --dilate-mm 10.0 --out-dir "$gdir" || true
    fi
  fi
done

# 2B) Track-B SSL & Liver-ROI CV5 models
pool_and_eval_cv5() {
  local tag="$1" res_cfg="$2" bb_json="$3"
  if [[ -z "$res_cfg" || ! -d "$res_cfg" ]]; then
    return 0
  fi
  for fold in 0 1 2 3 4; do
    local vdir="$res_cfg/fold_${fold}/validation"
    [[ -f "$vdir/summary.json" ]] || return 0
    (( $(ls -1 "$vdir"/TriALS-*.npz 2>/dev/null | wc -l || true) >= 16 )) || return 0
  done

  echo "[80-OOF TrackB $tag] All 5 folds found in $res_cfg!"
  local out="$TRIALS_WORK_DIR/eval/$tag"
  local oof_raw="$out/oof_raw_preds"
  local oof_prob="$out/oof_probs"
  mkdir -p "$oof_raw" "$oof_prob"

  for fold in 0 1 2 3 4; do
    local vdir="$res_cfg/fold_${fold}/validation"
    local src="$vdir"
    if [[ -n "$bb_json" && -f "$bb_json" ]]; then
      src="$out/uncropped_fold_${fold}"
      if [[ ! -f "$src/summary.json" ]]; then
        echo "[80-OOF $tag | fold $fold] Uncropping to native grid..."
        "$EVAL_PY" "$REPO_ROOT/scripts/uncrop_predictions.py" \
          --src-dir "$vdir" --bbox-json "$bb_json" --native-gt-dir "$GT501" --out-dir "$src" || return 0
      fi
    fi
    for f in "$src"/TriALS-*.nii.gz; do ln -sfn "$f" "$oof_raw/$(basename "$f")"; done
    for f in "$src"/TriALS-*.npz; do ln -sfn "$f" "$oof_prob/$(basename "$f")"; done
  done

  local n_nii n_npz
  n_nii="$(ls -1 "$oof_raw"/TriALS-*.nii.gz 2>/dev/null | wc -l || true)"
  n_npz="$(ls -1 "$oof_prob"/TriALS-*.npz 2>/dev/null | wc -l || true)"
  (( n_nii >= 80 && n_npz >= 80 )) || return 0

  if [[ ! -f "$out/official_raw/metrics.csv" ]]; then
    echo "[80-OOF $tag] Official raw evaluation (80 cases)..."
    "$EVAL_PY" -m trials_g02.eval.official_eval --splits-json "$SPLITS" \
      --pred-dir "$oof_raw" --gt-dir "$GT501" --metrics-dir "$out/official_raw" || true
    "$EVAL_PY" -m trials_g02.eval.diagnostics --splits-json "$SPLITS" \
      --pred-dir "$oof_raw" --gt-dir "$GT501" --out-dir "$out/diagnostics_raw" || true
  fi
  for preset in $SINGLE_PRESETS; do
    if [[ ! -f "$out/calibrated_${preset}/nested_oof_official_metrics/metrics.csv" ]]; then
      echo "[80-OOF $tag] Nested 5-fold Hysteresis ($preset, 80 cases)..."
      "$EVAL_PY" -m trials_g02.postprocess.calibrate --splits "$SPLITS" --grid-preset "$preset" \
        --workers "$EW" --prob-dir "$oof_prob" --gt-dir "$GT501" --out-dir "$out/calibrated_${preset}" || true
      "$EVAL_PY" -m trials_g02.eval.diagnostics --splits-json "$SPLITS" \
        --pred-dir "$out/calibrated_${preset}/nested_oof_predictions" \
        --gt-dir "$GT501" --out-dir "$out/diagnostics_${preset}" || true
    fi
  done
  if (( have_liver == 1 )); then
    local gdir="$TRIALS_WORK_DIR/eval/GATE10_${tag}_v3"
    if [[ -d "$out/calibrated_v3/nested_oof_predictions" && ! -f "$gdir/official/metrics.csv" ]]; then
      "$EVAL_PY" "$REPO_ROOT/scripts/eval_liver_gate.py" --mode gate --splits-json "$SPLITS" \
        --gt-dir "$GT501" --liver-dir "$LIVER_DIR" \
        --pred-dir "$out/calibrated_v3/nested_oof_predictions" \
        --dilate-mm 10.0 --out-dir "$gdir" || true
    fi
  fi
}

BB507="$nnUNet_raw/Dataset507_TriALS_LiverRaw_SSL/liver_bboxes.json"
BB503="$nnUNet_raw/Dataset503_TriALS_Venous_MW_LiverSDM/liver_bboxes.json"
BB504="$nnUNet_raw/Dataset504_TriALS_Venous_Raw_LiverCrop/liver_bboxes.json"

pool_and_eval_cv5 "SSL507_CNN_Blob025"        "$(find_cfg "$RES_SSL" "Dataset507_*" "PretrainedTrainer_TriALS_Blob025_250ep"        "*nnFoundationCNN*")" "$BB507"
pool_and_eval_cv5 "SSL507_CNN_Blob050"        "$(find_cfg "$RES_SSL" "Dataset507_*" "PretrainedTrainer_TriALS_Blob050_250ep"        "*nnFoundationCNN*")" "$BB507"
pool_and_eval_cv5 "SSL507_CNN_Blob025_TopK10" "$(find_cfg "$RES_SSL" "Dataset507_*" "PretrainedTrainer_TriALS_Blob025_TopK10_250ep" "*nnFoundationCNN*")" "$BB507"
pool_and_eval_cv5 "SSL507_CNN_Plain"          "$(find_cfg "$RES_SSL" "Dataset507_*" "PretrainedTrainer_TriALS_250ep"                "*nnFoundationCNN*")" "$BB507"
pool_and_eval_cv5 "SSL505_CNN_Blob025"        "$(find_cfg "$RES_SSL" "Dataset505_*" "PretrainedTrainer_TriALS_Blob025_250ep"        "*nnFoundationCNN*")" ""
pool_and_eval_cv5 "SSL505_CNN_Plain"          "$(find_cfg "$RES_SSL" "Dataset505_*" "PretrainedTrainer_TriALS_250ep"                "*nnFoundationCNN*")" ""
pool_and_eval_cv5 "TB503_ResEncL_LiverSDM"    "$(find_cfg "$RES_A"   "Dataset503_*" "nnUNetTrainer_TriALS_InstVolBlob_250ep"        "nnUNetResEncUNetLPlans")" "$BB503"
pool_and_eval_cv5 "TB504_ResEncL_LiverRaw"    "$(find_cfg "$RES_A"   "Dataset504_*" "nnUNetTrainer_TriALS_InstVolRaw_250ep"         "nnUNetResEncUNetLPlans")" "$BB504"

# ------------------------------------------------------------------
# 3. 80-Case 5-Fold Track-A, Track-B & Cross-Paradigm OOF Super-Ensembles (FAST!)
# ------------------------------------------------------------------
run_oof80_ens() {
  local fusion="$1" name="$2" w_csv="$3"; shift 3
  local dirs=()
  for m in "$@"; do
    local pd="$TRIALS_WORK_DIR/eval/$m/oof_probs"
    if [[ ! -d "$pd" ]] || (( $(ls -1 "$pd"/TriALS-*.npz 2>/dev/null | wc -l || true) < 80 )); then
      return 0
    fi
    dirs+=("$pd")
  done
  local out="$TRIALS_WORK_DIR/eval/ENS_OOF_${name}"
  local w_args=()
  if [[ -n "$w_csv" && "$w_csv" != "equal" ]]; then
    IFS=',' read -r -a w_arr <<< "$w_csv"
    w_args=(--weights "${w_arr[@]}")
  fi
  if [[ ! -f "$out/official_argmax/metrics.csv" ]]; then
    echo "[80-OOF-ENS $name ($fusion, w=$w_csv)] Fusing ${#dirs[@]} models across 80 cases: $*"
    "$EVAL_PY" "$REPO_ROOT/scripts/eval_ensemble.py" \
      --prob-dirs "${dirs[@]}" "${w_args[@]}" --fusion "$fusion" \
      --splits-json "$SPLITS" --gt-dir "$GT501" --out-dir "$out" \
      --save-probs --workers "$EW" || true
  fi
  for preset in $ENSEMBLE_PRESETS; do
    if [[ -d "$out/probs_fused" && ! -f "$out/calibrated_${preset}/nested_oof_official_metrics/metrics.csv" ]]; then
      echo "[80-OOF-ENS $name] Nested 5-fold Hysteresis ($preset, 80 cases)..."
      "$EVAL_PY" -m trials_g02.postprocess.calibrate --splits "$SPLITS" --grid-preset "$preset" \
        --workers "$EW" --prob-dir "$out/probs_fused" --gt-dir "$GT501" --out-dir "$out/calibrated_${preset}" || true
      "$EVAL_PY" -m trials_g02.eval.diagnostics --splits-json "$SPLITS" \
        --pred-dir "$out/calibrated_${preset}/nested_oof_predictions" \
        --gt-dir "$GT501" --out-dir "$out/diagnostics_${preset}" || true
    fi
  done
  if (( have_liver == 1 )); then
    local gdir="$TRIALS_WORK_DIR/eval/GATE10_ENS_${name}_v3"
    if [[ -d "$out/calibrated_v3/nested_oof_predictions" && ! -f "$gdir/official/metrics.csv" ]]; then
      "$EVAL_PY" "$REPO_ROOT/scripts/eval_liver_gate.py" --mode gate --splits-json "$SPLITS" \
        --gt-dir "$GT501" --liver-dir "$LIVER_DIR" \
        --pred-dir "$out/calibrated_v3/nested_oof_predictions" \
        --dilate-mm 10.0 --out-dir "$gdir" || true
    fi
  fi
}

# Core Flagship 80-Case Ensembles (Run FIRST so FAST_CORE_ONLY=1 covers ALL paradigms!)
run_oof80_ens arith  "M5Lrawb025_M5Lb05"                  equal       M5_ResEncL_raw_b025 M5_ResEncL_b05
run_oof80_ens arith  "M5Lrawb025_M5Lb05_M3"               equal       M5_ResEncL_raw_b025 M5_ResEncL_b05 M3
run_oof80_ens arith  "TrackA_4m_B1_M3_M5raw_M5mw"         equal       B1 M3 M5_ResEncL_raw_b025 M5_ResEncL_b05
run_oof80_ens arith  "SSL507b025_SSL505plain"             equal       SSL507_CNN_Blob025 SSL505_CNN_Plain
run_oof80_ens arith  "SSL507b025_SSL505b025"              equal       SSL507_CNN_Blob025 SSL505_CNN_Blob025
run_oof80_ens arith  "SSL507b025_SSL505plain_SSL505b025"  equal       SSL507_CNN_Blob025 SSL505_CNN_Plain SSL505_CNN_Blob025
run_oof80_ens arith  "SSL507b025_M5Lraw_M5Lb05"           equal       SSL507_CNN_Blob025 M5_ResEncL_raw_b025 M5_ResEncL_b05
run_oof80_ens arith  "GRAND80_SSL507_SSL505plain_M5raw_M5mw"     equal       SSL507_CNN_Blob025 SSL505_CNN_Plain M5_ResEncL_raw_b025 M5_ResEncL_b05
run_oof80_ens hybrid "GRAND80_SSL507_SSL505plain_M5raw_M5mw_hyb" equal       SSL507_CNN_Blob025 SSL505_CNN_Plain M5_ResEncL_raw_b025 M5_ResEncL_b05
run_oof80_ens arith  "GRAND80_SSL3_M5raw_M5mw"                   equal       SSL507_CNN_Blob025 SSL505_CNN_Plain SSL505_CNN_Blob025 M5_ResEncL_raw_b025 M5_ResEncL_b05
run_oof80_ens arith  "GRAND80_ALL6"                              equal       SSL507_CNN_Blob025 SSL505_CNN_Plain SSL505_CNN_Blob025 M5_ResEncL_raw_b025 M5_ResEncL_b05 M3

if (( FAST_CORE_ONLY == 0 )); then
  run_oof80_ens hybrid "M5Lrawb025_M5Lb05_hybrid"           equal       M5_ResEncL_raw_b025 M5_ResEncL_b05
  run_oof80_ens hybrid "M5Lrawb025_M5Lb05_M3_hybrid"        equal       M5_ResEncL_raw_b025 M5_ResEncL_b05 M3
  run_oof80_ens hybrid "SSL507b025_SSL505plain_hyb"         equal       SSL507_CNN_Blob025 SSL505_CNN_Plain
  run_oof80_ens hybrid "SSL507b025_SSL505b025_hyb"          equal       SSL507_CNN_Blob025 SSL505_CNN_Blob025
  run_oof80_ens hybrid "SSL507b025_SSL505plain_SSL505b025_hyb" equal    SSL507_CNN_Blob025 SSL505_CNN_Plain SSL505_CNN_Blob025
  run_oof80_ens arith  "SSL507b025_M5Lraw"                  equal       SSL507_CNN_Blob025 M5_ResEncL_raw_b025
  run_oof80_ens hybrid "SSL507b025_M5Lraw_hyb"              equal       SSL507_CNN_Blob025 M5_ResEncL_raw_b025
  run_oof80_ens hybrid "SSL507b025_M5Lraw_M5Lb05_hyb"       equal       SSL507_CNN_Blob025 M5_ResEncL_raw_b025 M5_ResEncL_b05
  run_oof80_ens arith  "SSL507b025_M5Lraw_M5Lb05_wSSL2"     "2,1,1"     SSL507_CNN_Blob025 M5_ResEncL_raw_b025 M5_ResEncL_b05
  run_oof80_ens arith  "SSL507b025_M5Lraw_M5Lb05_M3"        equal       SSL507_CNN_Blob025 M5_ResEncL_raw_b025 M5_ResEncL_b05 M3
  run_oof80_ens arith  "GRAND80_SSL507_SSL505plain_M5raw_M5mw_w"   "2,1.5,1,1" SSL507_CNN_Blob025 SSL505_CNN_Plain M5_ResEncL_raw_b025 M5_ResEncL_b05
  run_oof80_ens arith  "GRAND80_SSL507_SSL505_M5raw_M5mw"          equal       SSL507_CNN_Blob025 SSL505_CNN_Blob025 M5_ResEncL_raw_b025 M5_ResEncL_b05
  run_oof80_ens hybrid "GRAND80_SSL507_SSL505_M5raw_M5mw_hyb"      equal       SSL507_CNN_Blob025 SSL505_CNN_Blob025 M5_ResEncL_raw_b025 M5_ResEncL_b05
  run_oof80_ens hybrid "GRAND80_SSL3_M5raw_M5mw_hyb"               equal       SSL507_CNN_Blob025 SSL505_CNN_Plain SSL505_CNN_Blob025 M5_ResEncL_raw_b025 M5_ResEncL_b05
fi

# ------------------------------------------------------------------
# 4. Publish Ranked Fold-0 + 80-Case Summaries & Paired Stats BEFORE Reranker!
# ------------------------------------------------------------------
publish_tables() {
  local phase="$1"
  local REF_B1="$TRIALS_WORK_DIR/eval/B1/official_raw"
  if [[ -f "$REF_B1/per_case_metrics.csv" ]]; then
    local cands=() names=()
    while IFS= read -r pcsv; do
      local d; d="$(dirname "$pcsv")"
      [[ "$d" == "$REF_B1" ]] && continue
      (( $(wc -l < "$pcsv") >= 80 )) || continue
      names+=("${d#$TRIALS_WORK_DIR/eval/}")
      cands+=("$d")
    done < <(find "$TRIALS_WORK_DIR/eval" -name per_case_metrics.csv | sort)
    if (( ${#cands[@]} > 0 )); then
      echo ">>> [PAIRED STATS ($phase) VS B1_raw_80oof]:"
      "$EVAL_PY" "$REPO_ROOT/scripts/eval_oof_compare.py" \
        --ref "$REF_B1" --ref-name "B1_raw_80oof" \
        --cands "${cands[@]}" --cand-names "${names[@]}" \
        --out-json "$TRIALS_WORK_DIR/eval/paired_stats_vs_B1raw.json" || true
    fi
  fi
  # Direct Track-B vs Best Track-A 80-case paired significance test
  local REF_A=""
  for cand_a in \
    "$TRIALS_WORK_DIR/eval/ENS_OOF_TrackA_4m_B1_M3_M5raw_M5mw/calibrated_v3/nested_oof_official_metrics" \
    "$TRIALS_WORK_DIR/eval/ENS_OOF_M5Lrawb025_M5Lb05_M3/calibrated_v3/nested_oof_official_metrics" \
    "$TRIALS_WORK_DIR/eval/ENS_OOF_M5Lrawb025_M3/calibrated_v3/nested_oof_official_metrics"; do
    if [[ -f "$cand_a/per_case_metrics.csv" ]] && (( $(wc -l < "$cand_a/per_case_metrics.csv") >= 80 )); then
      REF_A="$cand_a"
      break
    fi
  done
  if [[ -n "$REF_A" ]]; then
    local acands=() anames=()
    while IFS= read -r pcsv; do
      local d; d="$(dirname "$pcsv")"
      [[ "$d" == "$REF_A" ]] && continue
      (( $(wc -l < "$pcsv") >= 80 )) || continue
      local rel="${d#$TRIALS_WORK_DIR/eval/}"
      if [[ "$rel" == *SSL* || "$rel" == *GRAND80* || "$rel" == GATE10_* ]]; then
        anames+=("$rel")
        acands+=("$d")
      fi
    done < <(find "$TRIALS_WORK_DIR/eval" -name per_case_metrics.csv | sort)
    if (( ${#acands[@]} > 0 )); then
      echo ">>> [PAIRED STATS ($phase) VS Best_TrackA (${REF_A#$TRIALS_WORK_DIR/eval/})]:"
      "$EVAL_PY" "$REPO_ROOT/scripts/eval_oof_compare.py" \
        --ref "$REF_A" --ref-name "${REF_A#$TRIALS_WORK_DIR/eval/}" \
        --cands "${acands[@]}" --cand-names "${anames[@]}" \
        --out-json "$TRIALS_WORK_DIR/eval/paired_stats_vs_TrackA.json" || true
    fi
  fi

  "$EVAL_PY" - "$phase" <<'PY'
import os, sys
from pathlib import Path
from trials_g02.eval.official_eval import compute_course_ranks, parse_official_metrics_csv

phase = sys.argv[1]
work = Path(os.environ["TRIALS_WORK_DIR"])
cols = [
    ("lesion_dice_per_case", "Dice/c"),
    ("lesion_dice", "LesDice"),
    ("lesion_precision", "Prec>.5"),
    ("lesion_precision_greater_zero", "Prec>0"),
    ("lesion_recall", "Rec>.5"),
    ("lesion_recall_greater_zero", "Rec>0"),
]

# A) Fold-0 Track-B + SSL + Super-Ensemble Summary
f0 = {}
for base_name in ("eval_ssl", "eval_superens", "eval_trackb"):
    bd = work / base_name
    if bd.exists():
        for mcsv in sorted(bd.rglob("metrics.csv")):
            label = f"{base_name}/" + "/".join(mcsv.relative_to(bd).parts[:-1])
            try:
                f0[label] = parse_official_metrics_csv(mcsv)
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
        f0[k] = parse_official_metrics_csv(p)
if f0:
    ranked_f0 = compute_course_ranks(f0)
    lines = [
        f"# Track-B SSL + Liver-ROI + Cross-Paradigm Super-Ensemble Summary ({len(ranked_f0)} Fold-0 Runs | {phase})",
        "",
        "| # | Run | " + " | ".join(h for _, h in cols) + " | Mean6 | MeanRank |",
        "| ---: | :--- | " + " | ".join("---:" for _ in cols) + " | ---: | ---: |",
    ]
    for i, (name, vals) in enumerate(ranked_f0.items(), start=1):
        m6 = sum(vals[k] for k, _ in cols) / 6.0
        lines.append(f"| {i} | `{name}` | " + " | ".join(f"{vals[k]:.4f}" for k, _ in cols) + f" | {m6:.4f} | {vals['mean_rank']:.3f} |")
    txt = "\n".join(lines) + "\n"
    (work / "SUPERENS_SUMMARY.md").write_text(txt, encoding="utf-8")
    print("\n".join(lines[:60]))

# B) Full 80-Case 5-Fold OOF Grand Summary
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
        f"# Full 80-Case 5-Fold OOF Grand Summary ({len(ranked80)} Runs | {phase}, 183 Lesions, 6/6 Empty Scans)",
        "",
        "| # | Run | " + " | ".join(h for _, h in cols) + " | Mean6 | MeanRank |",
        "| ---: | :--- | " + " | ".join("---:" for _ in cols) + " | ---: | ---: |",
    ]
    for i, (name, vals) in enumerate(ranked80.items(), start=1):
        m6 = sum(vals[k] for k, _ in cols) / 6.0
        lines80.append(f"| {i} | `{name}` | " + " | ".join(f"{vals[k]:.4f}" for k, _ in cols) + f" | {m6:.4f} | {vals['mean_rank']:.3f} |")
    txt80 = "\n".join(lines80) + "\n"
    (work / "OOF80_GRAND_SUMMARY.md").write_text(txt80, encoding="utf-8")
    print(txt80)

    # Print calibrated deploy_params + stratified diagnostics (China/Egypt + size bins) for key runs!
    import json
    from trials_g02.eval.diagnostics import run_diagnostics
    splits = json.loads(Path(os.environ["REPO_ROOT"], "artifacts/splits_5fold.json").read_text(encoding="utf-8"))
    all_cids = [c for s in splits for c in s["val"]]
    gt_dir = Path(os.environ["nnUNet_raw"]) / "Dataset501_TriALS_Venous/labelsTr"
    diag_targets = list(ranked80.keys())[:10]
    for extra_k in (
        "B1/official_raw",
        "B1/calibrated_v3/nested_oof_official_metrics",
        "M5_ResEncL_raw_b025/calibrated_v3/nested_oof_official_metrics",
        "ENS_OOF_TrackA_4m_B1_M3_M5raw_M5mw/calibrated_v3/nested_oof_official_metrics",
        "ENS_OOF_M5Lrawb025_M5Lb05_M3/calibrated_v3/nested_oof_official_metrics",
        "SSL507_CNN_Blob025/calibrated_v3/nested_oof_official_metrics",
        "GATE10_SSL507_CNN_Blob025_v3/official",
        "SSL505_CNN_Plain/calibrated_v3/nested_oof_official_metrics",
        "GATE10_SSL505_CNN_Plain_v3/official",
    ):
        if extra_k in m80 and extra_k not in diag_targets:
            diag_targets.append(extra_k)
    print(f">>> [STRATIFIED DIAGNOSTICS & DEPLOY PARAMS ({phase})]:")
    for key in diag_targets:
        mdir = eval_root / key
        # Locate corresponding predictions dir
        pdir = None
        for cand_p in (
            mdir.parent / "nested_oof_predictions",
            mdir.parent / "preds_gated",
            mdir.parent / "preds",
            mdir.parent / "oof_raw_preds",
            mdir.parent / "predictions",
        ):
            if cand_p.is_dir() and len(list(cand_p.glob("TriALS-*.nii.gz"))) >= 80:
                pdir = cand_p
                break
        ddir = mdir.parent / "diagnostics_auto"
        summ_f = ddir / "diagnostics_summary.json"
        if not summ_f.exists() and pdir is not None:
            try:
                run_diagnostics(all_cids, pdir, gt_dir, ddir)
            except Exception as exc:
                print(f"  [diag warn] {key}: {exc}")
        if summ_f.exists():
            d = json.loads(summ_f.read_text(encoding="utf-8"))
            ch = d.get("by_center", {}).get("China", {})
            eg = d.get("by_center", {}).get("Egypt", {})
            sz = d.get("size_stratified_recall", {})
            sz_str = " | ".join(
                f"{b}:R.5={sz[b]['recall_iou_gt05']:.3f}/R0={sz[b]['recall_iou_gt0']:.3f}(n={sz[b]['n_lesions']})"
                for b in ("<100", "100-1k", "1k-10k", ">=10k") if b in sz
            )
            print(
                f"  - `{key}` | China(n={ch.get('n_cases',0)}): D={ch.get('mean_case_dice',0):.4f}, P.5={ch.get('prec_gt05',0):.4f}, R.5={ch.get('rec_gt05',0):.4f} "
                f"| Egypt(n={eg.get('n_cases',0)}): D={eg.get('mean_case_dice',0):.4f}, P.5={eg.get('prec_gt05',0):.4f}, R.5={eg.get('rec_gt05',0):.4f} "
                f"| {sz_str}"
            )
        dp = mdir.parent / "deploy_params.json"
        if dp.exists():
            print(f"    deploy_params: {dp.read_text(encoding='utf-8').strip()}")
PY
}

publish_tables "PRE_RERANKER"

# ------------------------------------------------------------------
# 5. Leak-Free 80-Case L2 CC FP Rerankers (Priority Order: Champions First!)
# ------------------------------------------------------------------
if (( RUN_RERANKER == 1 )); then
  RERANK_TARGETS=(
    SSL507_CNN_Blob025
    SSL505_CNN_Plain
    SSL505_CNN_Blob025
    M5_ResEncL_raw_b025
    M5_ResEncL_b05
    ENS_OOF_TrackA_4m_B1_M3_M5raw_M5mw
    ENS_OOF_SSL507b025_SSL505plain
    ENS_OOF_SSL507b025_SSL505b025
    ENS_OOF_GRAND80_SSL507_SSL505plain_M5raw_M5mw
    ENS_OOF_GRAND80_SSL507_SSL505_M5raw_M5mw
    ENS_OOF_GRAND80_SSL3_M5raw_M5mw
    ENS_OOF_GRAND80_ALL6
    ENS_OOF_M5Lrawb025_M5Lb05_M3
    ENS_OOF_SSL507b025_M5Lraw_M5Lb05
  )
  for tag in "${RERANK_TARGETS[@]}"; do
    parent="$TRIALS_WORK_DIR/eval/$tag"
    odir="$parent/oof_probs"
    [[ -d "$odir" ]] || odir="$parent/probs_fused"
    [[ -d "$odir" ]] || continue
    (( $(ls -1 "$odir"/TriALS-*.npz 2>/dev/null | wc -l || true) >= 80 )) || continue
    rout="$parent/cc_reranker_80oof"
    [[ -f "$rout/reranker_summary.json" ]] && continue
    extra=(--ct-dir "$CT501" --ablate)
    (( have_liver == 1 )) && extra+=(--liver-dir "$LIVER_DIR")
    if [[ -f "$parent/ensemble_meta.json" ]]; then
      mapfile -t mdirs < <("$EVAL_PY" -c "import json; print('\n'.join(json.load(open('$parent/ensemble_meta.json'))['prob_dirs']))" 2>/dev/null || true)
      if (( ${#mdirs[@]} >= 2 )); then
        extra+=(--member-prob-dirs "${mdirs[@]}")
      fi
    fi
    echo "[80-OOF CC-Reranker] Running on $tag ..."
    "$EVAL_PY" "$REPO_ROOT/scripts/eval_cc_reranker.py" \
      --prob-dir "$odir" --gt-dir "$GT501" --splits-json "$SPLITS" \
      --tau-grow 0.25 --min-seed 0.45 "${extra[@]}" --out-dir "$rout" || true
  done
  publish_tables "POST_RERANKER"
fi

echo "========== [EVAL 80-CASE GRAND OOF DONE] $(date -u '+%Y-%m-%d %H:%M:%S UTC') =========="
