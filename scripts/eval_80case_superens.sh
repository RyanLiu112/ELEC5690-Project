#!/usr/bin/env bash
# Full 80-Case 5-Fold Cross-Paradigm OOF Evaluator (Track A + Track B SSL + Liver-ROI).
#
# Idempotent and safe to call from any background spare-CPU worker while GPUs train.
# Uses `/opt/trials_venv/bin/python` (numpy 1.26.4 + medpy 0.5.2) and unmodified
# `vendor/trials_eval/evaluate.py`.
#
# What it does:
#   1. Evaluates zero-shot Cross-Center LOCO Dataset509 (60 Egypt -> 20 China, venous-only)
#      if its validation/summary.json is ready.
#   2. Discovers every Track-B SSL (`nnUNet_results_ssl`) and Liver-ROI (`503`/`504`) model
#      that has all 5 folds (0..4) validated with >=16 .npz each, uncrops back to native
#      CT grid, pools 80-case OOF, and runs official raw + nested 5-fold Hyst v2/v3 +
#      LiverGate 10mm + leak-free 80-case 3D CC FP Reranker.
#   3. Builds & evaluates 80-case Cross-Paradigm OOF Super-Ensembles (SSL + Liver-ROI +
#      Track-A Wave 4a/CV5 flagships), including ensemble-consensus CC Reranker!
#   4. Computes paired bootstrap 95% CI & Wilcoxon p-values vs B1 raw (80 cases) and writes
#      ranked `OOF80_GRAND_SUMMARY.md`.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
export REPO_ROOT
export TRIALS_BN_ROOT="${TRIALS_BN_ROOT:-/mnt/bn/videocut-dreamina/lrz}"
export TRIALS_WORK_DIR="${TRIALS_WORK_DIR:-/mnt/bn/videocut-dreamina/lrz/ELEC5690-Project/work}"
export nnUNet_raw="$TRIALS_WORK_DIR/nnUNet_raw"
export nnUNet_preprocessed="$TRIALS_WORK_DIR/nnUNet_preprocessed"
export PYTHONPATH="$REPO_ROOT/src:${PYTHONPATH:-}"
export MPLCONFIGDIR="/tmp/matplotlib"
mkdir -p "$MPLCONFIGDIR"

EVAL_PY="/opt/trials_venv/bin/python"
[[ -x "$EVAL_PY" ]] || EVAL_PY="$(command -v python3)"
EW="${EVAL_WORKERS:-6}"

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
  if [[ -f "$ob509/official/metrics.csv" ]]; then
    echo ">>> [LOCO 509 SSL Egypt60->China20] Raw official metrics:"
    cat "$ob509/official/metrics.csv"
  fi
fi

# ------------------------------------------------------------------
# 2. Pool & evaluate any completed 5-fold Track-B SSL / Liver-ROI model
# ------------------------------------------------------------------
pool_and_eval_cv5() {
  local tag="$1" res_cfg="$2" bb_json="$3"
  [[ -d "$res_cfg" ]] || return 0
  for fold in 0 1 2 3 4; do
    local vdir="$res_cfg/fold_${fold}/validation"
    [[ -f "$vdir/summary.json" ]] || return 0
    (( $(ls -1 "$vdir"/TriALS-*.npz 2>/dev/null | wc -l || true) >= 16 )) || return 0
  done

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
  for preset in v2 v3; do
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
    if [[ ! -f "$out/cc_reranker_80oof/reranker_summary.json" ]]; then
      echo "[80-OOF $tag] Leak-free 80-case L2 CC Reranker..."
      "$EVAL_PY" "$REPO_ROOT/scripts/eval_cc_reranker.py" \
        --prob-dir "$oof_prob" --ct-dir "$CT501" --liver-dir "$LIVER_DIR" \
        --gt-dir "$GT501" --splits-json "$SPLITS" --tau-grow 0.25 --min-seed 0.45 \
        --ablate --out-dir "$out/cc_reranker_80oof" || true
    fi
  fi
}

find_cfg() {
  local root="$1" ds_glob="$2" tr="$3" pl_glob="$4"
  ls -d "$root"/$ds_glob/"${tr}__${pl_glob}__3d_fullres" 2>/dev/null | head -n 1 || true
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

# Also ensure completed Track-A CV5 models get CC Reranker if missing
for tag in B1 M3 M5_ResEncL_raw_b025 M5_ResEncL_b05; do
  od="$TRIALS_WORK_DIR/eval/$tag"
  if [[ -d "$od/oof_probs" ]] && (( $(ls -1 "$od/oof_probs"/TriALS-*.npz 2>/dev/null | wc -l || true) >= 80 )); then
    if [[ ! -f "$od/cc_reranker_80oof/reranker_summary.json" ]]; then
      extra=(--ct-dir "$CT501" --ablate)
      (( have_liver == 1 )) && extra+=(--liver-dir "$LIVER_DIR")
      echo "[80-OOF $tag] Leak-free 80-case L2 CC Reranker..."
      "$EVAL_PY" "$REPO_ROOT/scripts/eval_cc_reranker.py" \
        --prob-dir "$od/oof_probs" --gt-dir "$GT501" --splits-json "$SPLITS" \
        --tau-grow 0.25 --min-seed 0.45 "${extra[@]}" --out-dir "$od/cc_reranker_80oof" || true
    fi
  fi
done

# ------------------------------------------------------------------
# 3. 80-Case 5-Fold Cross-Paradigm OOF Super-Ensembles + Consensus Reranker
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
  for preset in v2 v3; do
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
    if [[ -d "$out/probs_fused" && ! -f "$out/cc_reranker_80oof/reranker_summary.json" ]]; then
      echo "[80-OOF-ENS $name] Leak-free 80-case L2 CC Reranker (with member consensus + HU + liver)..."
      "$EVAL_PY" "$REPO_ROOT/scripts/eval_cc_reranker.py" \
        --prob-dir "$out/probs_fused" --member-prob-dirs "${dirs[@]}" \
        --ct-dir "$CT501" --liver-dir "$LIVER_DIR" \
        --gt-dir "$GT501" --splits-json "$SPLITS" --tau-grow 0.25 --min-seed 0.45 \
        --ablate --out-dir "$out/cc_reranker_80oof" || true
    fi
  fi
}

# Pure Track-B SSL / Liver-ROI 80-case pairs
run_oof80_ens arith  "SSL507b025_SSL505plain"          equal     SSL507_CNN_Blob025 SSL505_CNN_Plain
run_oof80_ens hybrid "SSL507b025_SSL505plain_hyb"      equal     SSL507_CNN_Blob025 SSL505_CNN_Plain
run_oof80_ens arith  "SSL507b025_SSL505b025"           equal     SSL507_CNN_Blob025 SSL505_CNN_Blob025
run_oof80_ens hybrid "SSL507b025_SSL505b025_hyb"       equal     SSL507_CNN_Blob025 SSL505_CNN_Blob025
run_oof80_ens arith  "SSL507b025_SSL505plain_SSL505b025" equal   SSL507_CNN_Blob025 SSL505_CNN_Plain SSL505_CNN_Blob025
run_oof80_ens arith  "SSL507b025_SSL507b050"           equal     SSL507_CNN_Blob025 SSL507_CNN_Blob050
run_oof80_ens hybrid "SSL507b025_SSL507b050_hyb"       equal     SSL507_CNN_Blob025 SSL507_CNN_Blob050
run_oof80_ens arith  "SSL507b025_SSL507topk"           equal     SSL507_CNN_Blob025 SSL507_CNN_Blob025_TopK10
run_oof80_ens hybrid "SSL507b025_SSL507topk_hyb"       equal     SSL507_CNN_Blob025 SSL507_CNN_Blob025_TopK10
run_oof80_ens arith  "SSL507b025_TB503L"               equal     SSL507_CNN_Blob025 TB503_ResEncL_LiverSDM
run_oof80_ens hybrid "SSL507b025_TB503L_hyb"           equal     SSL507_CNN_Blob025 TB503_ResEncL_LiverSDM

# Cross-Paradigm Track-B SSL + Track-A Scratch 80-case Super-Ensembles
run_oof80_ens arith  "SSL507b025_M5Lraw"               equal     SSL507_CNN_Blob025 M5_ResEncL_raw_b025
run_oof80_ens hybrid "SSL507b025_M5Lraw_hyb"           equal     SSL507_CNN_Blob025 M5_ResEncL_raw_b025
run_oof80_ens arith  "SSL507b025_M5Lraw_M5Lb05"        equal     SSL507_CNN_Blob025 M5_ResEncL_raw_b025 M5_ResEncL_b05
run_oof80_ens hybrid "SSL507b025_M5Lraw_M5Lb05_hyb"    equal     SSL507_CNN_Blob025 M5_ResEncL_raw_b025 M5_ResEncL_b05
run_oof80_ens arith  "SSL507b025_M5Lraw_M5Lb05_wSSL2"  "2,1,1"   SSL507_CNN_Blob025 M5_ResEncL_raw_b025 M5_ResEncL_b05
run_oof80_ens arith  "SSL507b025_M5Lraw_M5Lb05_M3"     equal     SSL507_CNN_Blob025 M5_ResEncL_raw_b025 M5_ResEncL_b05 M3
run_oof80_ens hybrid "SSL507b025_M5Lraw_M5Lb05_M3_hyb" equal     SSL507_CNN_Blob025 M5_ResEncL_raw_b025 M5_ResEncL_b05 M3
run_oof80_ens arith  "GRAND80_SSL507_SSL505plain_M5raw_M5mw"     equal       SSL507_CNN_Blob025 SSL505_CNN_Plain M5_ResEncL_raw_b025 M5_ResEncL_b05
run_oof80_ens hybrid "GRAND80_SSL507_SSL505plain_M5raw_M5mw_hyb" equal       SSL507_CNN_Blob025 SSL505_CNN_Plain M5_ResEncL_raw_b025 M5_ResEncL_b05
run_oof80_ens arith  "GRAND80_SSL507_SSL505plain_M5raw_M5mw_w"   "2,1.5,1,1" SSL507_CNN_Blob025 SSL505_CNN_Plain M5_ResEncL_raw_b025 M5_ResEncL_b05
run_oof80_ens arith  "GRAND80_SSL3_M5raw_M5mw"                   equal       SSL507_CNN_Blob025 SSL505_CNN_Plain SSL505_CNN_Blob025 M5_ResEncL_raw_b025 M5_ResEncL_b05
run_oof80_ens hybrid "GRAND80_SSL3_M5raw_M5mw_hyb"               equal       SSL507_CNN_Blob025 SSL505_CNN_Plain SSL505_CNN_Blob025 M5_ResEncL_raw_b025 M5_ResEncL_b05
run_oof80_ens arith  "GRAND80_SSL507_SSL505_M5raw_M5mw"     equal       SSL507_CNN_Blob025 SSL505_CNN_Blob025 M5_ResEncL_raw_b025 M5_ResEncL_b05
run_oof80_ens hybrid "GRAND80_SSL507_SSL505_M5raw_M5mw_hyb" equal       SSL507_CNN_Blob025 SSL505_CNN_Blob025 M5_ResEncL_raw_b025 M5_ResEncL_b05
run_oof80_ens arith  "GRAND80_SSL507_SSL505_M5raw_M5mw_w"   "2,1.5,1,1" SSL507_CNN_Blob025 SSL505_CNN_Blob025 M5_ResEncL_raw_b025 M5_ResEncL_b05
run_oof80_ens arith  "GRAND80_SSL507_SSLtopk_M5raw_M5mw"    equal       SSL507_CNN_Blob025 SSL507_CNN_Blob025_TopK10 M5_ResEncL_raw_b025 M5_ResEncL_b05
run_oof80_ens hybrid "GRAND80_SSL507_SSLtopk_M5raw_M5mw_hyb" equal      SSL507_CNN_Blob025 SSL507_CNN_Blob025_TopK10 M5_ResEncL_raw_b025 M5_ResEncL_b05
run_oof80_ens arith  "GRAND80_SSL507_SSL507b50_M5raw_M5mw"  equal       SSL507_CNN_Blob025 SSL507_CNN_Blob050 M5_ResEncL_raw_b025 M5_ResEncL_b05
run_oof80_ens arith  "GRAND80_SSL507_TB503L_M5raw_M5mw"     equal       SSL507_CNN_Blob025 TB503_ResEncL_LiverSDM M5_ResEncL_raw_b025 M5_ResEncL_b05

# ------------------------------------------------------------------
# 4. Paired Bootstrap 95% CI & Wilcoxon p vs B1_raw_80oof + Ranked Table
# ------------------------------------------------------------------
REF_B1="$TRIALS_WORK_DIR/eval/B1/official_raw"
if [[ -f "$REF_B1/per_case_metrics.csv" ]]; then
  cands=(); names=()
  while IFS= read -r pcsv; do
    d="$(dirname "$pcsv")"
    [[ "$d" == "$REF_B1" ]] && continue
    # Only include 80-case directories (check >= 79 rows)
    (( $(wc -l < "$pcsv") >= 80 )) || continue
    names+=("${d#$TRIALS_WORK_DIR/eval/}")
    cands+=("$d")
  done < <(find "$TRIALS_WORK_DIR/eval" -name per_case_metrics.csv | sort)
  if (( ${#cands[@]} > 0 )); then
    "$EVAL_PY" "$REPO_ROOT/scripts/eval_oof_compare.py" \
      --ref "$REF_B1" --ref-name "B1_raw_80oof" \
      --cands "${cands[@]}" --cand-names "${names[@]}" \
      --out-json "$TRIALS_WORK_DIR/eval/paired_stats_vs_B1raw.json" || true
  fi
fi

"$EVAL_PY" - <<'PY'
import os
from pathlib import Path
from trials_g02.eval.official_eval import compute_course_ranks, parse_official_metrics_csv

work = Path(os.environ["TRIALS_WORK_DIR"])
eval_root = work / "eval"
methods = {}
if eval_root.exists():
    for mcsv in sorted(eval_root.rglob("metrics.csv")):
        pcsv = mcsv.parent / "per_case_metrics.csv"
        if pcsv.exists():
            # Keep strict 80-case runs only
            if sum(1 for _ in pcsv.open("r", encoding="utf-8")) < 80:
                continue
        rel = "/".join(mcsv.relative_to(eval_root).parts[:-1])
        try:
            methods[rel] = parse_official_metrics_csv(mcsv)
        except Exception:
            pass

if methods:
    ranked = compute_course_ranks(methods)
    cols = [
        ("lesion_dice_per_case", "Dice/c"),
        ("lesion_dice", "LesDice"),
        ("lesion_precision", "Prec>.5"),
        ("lesion_precision_greater_zero", "Prec>0"),
        ("lesion_recall", "Rec>.5"),
        ("lesion_recall_greater_zero", "Rec>0"),
    ]
    lines = [
        f"# Full 80-Case 5-Fold OOF Grand Summary ({len(ranked)} Runs, 183 Lesions, 6/6 Empty Venous Scans)",
        "",
        "| # | Run | " + " | ".join(h for _, h in cols) + " | Mean6 | MeanRank |",
        "| ---: | :--- | " + " | ".join("---:" for _ in cols) + " | ---: | ---: |",
    ]
    for i, (name, vals) in enumerate(ranked.items(), start=1):
        m6 = sum(vals[k] for k, _ in cols) / 6.0
        lines.append(f"| {i} | `{name}` | " + " | ".join(f"{vals[k]:.4f}" for k, _ in cols) + f" | {m6:.4f} | {vals['mean_rank']:.3f} |")
    txt = "\n".join(lines) + "\n"
    print(txt)
    (work / "OOF80_GRAND_SUMMARY.md").write_text(txt, encoding="utf-8")
PY
echo "========== [EVAL 80-CASE GRAND OOF DONE] $(date -u '+%Y-%m-%d %H:%M:%S UTC') =========="
