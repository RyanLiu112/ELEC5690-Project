#!/usr/bin/env bash
# Non-blocking evaluator for all finished Track-B SSL (nnFoundationCNN/ViT) & Liver-ROI
# models + cross-paradigm Super-Ensembles (Fold 0) + LiverGate 10mm on Wave 4a #1 +
# Leak-free Nested-CV 3D CC FP Reranker ablation on any completed 80-case OOF dir.
#
# Safe to run while Job #8 (nnFoundationViT) or Job #9 (CV5) is still running: ONLY reads
# directories that already contain `summary.json` (or 80 .npz OOF files) and never modifies
# training checkpoints. Always runs official evaluation via `/opt/trials_venv/bin/python`.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
export PYTHONPATH="$REPO_ROOT/src:${PYTHONPATH:-}"
export TRIALS_WORK_DIR="${TRIALS_WORK_DIR:-/mnt/bn/videocut-dreamina/lrz/ELEC5690-Project/work}"
export MPLCONFIGDIR="/tmp/matplotlib"
mkdir -p "$MPLCONFIGDIR"

EVAL_PY="/opt/trials_venv/bin/python"
[[ -x "$EVAL_PY" ]] || EVAL_PY="$(command -v python3)"
EW="${EVAL_WORKERS:-8}"
RUN_RERANKER="${RUN_RERANKER:-1}"
ENSEMBLE_PRESETS="${ENSEMBLE_PRESETS:-v2 v3}"

SPLITS="$REPO_ROOT/artifacts/splits_5fold.json"
GT501="$TRIALS_WORK_DIR/nnUNet_raw/Dataset501_TriALS_Venous/labelsTr"
CT501="$TRIALS_WORK_DIR/nnUNet_raw/Dataset501_TriALS_Venous/imagesTr"
LIVER_DIR="$TRIALS_WORK_DIR/liver_masks_fast"
RES_A="$TRIALS_WORK_DIR/nnUNet_results"
RES_SSL="$TRIALS_WORK_DIR/nnUNet_results_ssl"
EVAL_SSL="$TRIALS_WORK_DIR/eval_ssl"
EVAL_SUPER="$TRIALS_WORK_DIR/eval_superens"
mkdir -p "$EVAL_SSL" "$EVAL_SUPER"

have_liver=0
if (( $(ls -1 "$LIVER_DIR"/TriALS-*.nii.gz 2>/dev/null | wc -l || true) >= 80 )); then
  have_liver=1
fi

eval_single_fold0() {
  local tag="$1" vdir="$2" base_out="$3"
  [[ -f "$vdir/summary.json" ]] || return 0
  local ob="$base_out/${tag}_fold0"
  if [[ ! -f "$ob/official/metrics.csv" ]]; then
    echo "[Eval] $tag -> $ob/official"
    "$EVAL_PY" -m trials_g02.eval.official_eval --splits-json "$SPLITS" --fold 0 \
      --pred-dir "$vdir" --gt-dir "$GT501" --metrics-dir "$ob/official" || true
    "$EVAL_PY" -m trials_g02.eval.diagnostics --splits-json "$SPLITS" --fold 0 \
      --pred-dir "$vdir" --gt-dir "$GT501" --out-dir "$ob/diagnostics" || true
  fi
  for preset in v2 v3; do
    if ls "$vdir"/*.npz >/dev/null 2>&1 && [[ ! -f "$ob/calibrated_${preset}/nested_oof_official_metrics/metrics.csv" ]]; then
      echo "[Calibrate $preset] $tag"
      "$EVAL_PY" -m trials_g02.postprocess.calibrate --splits "$SPLITS" --fold 0 --inner-k 4 \
        --grid-preset "$preset" --workers "$EW" --prob-dir "$vdir" --gt-dir "$GT501" \
        --out-dir "$ob/calibrated_${preset}" || true
      "$EVAL_PY" -m trials_g02.eval.diagnostics --splits-json "$SPLITS" --fold 0 \
        --pred-dir "$ob/calibrated_${preset}/nested_oof_predictions" --gt-dir "$GT501" \
        --out-dir "$ob/diagnostics_${preset}" || true
    fi
  done
  if (( have_liver == 1 )); then
    if [[ -d "$ob/calibrated_v3/nested_oof_predictions" && ! -f "$ob/gate10_v3/official/metrics.csv" ]]; then
      "$EVAL_PY" "$REPO_ROOT/scripts/eval_liver_gate.py" --mode gate --splits-json "$SPLITS" --fold 0 \
        --gt-dir "$GT501" --liver-dir "$LIVER_DIR" --pred-dir "$ob/calibrated_v3/nested_oof_predictions" \
        --dilate-mm 10.0 --out-dir "$ob/gate10_v3" || true
    fi
    if [[ ! -f "$ob/gate10_raw/official/metrics.csv" ]]; then
      "$EVAL_PY" "$REPO_ROOT/scripts/eval_liver_gate.py" --mode gate --splits-json "$SPLITS" --fold 0 \
        --gt-dir "$GT501" --liver-dir "$LIVER_DIR" --pred-dir "$vdir" \
        --dilate-mm 10.0 --out-dir "$ob/gate10_raw" || true
    fi
  fi
}

echo "========== [1] LiverGate 10mm on Wave 4a Track-A Champions =========="
if (( have_liver == 1 )); then
  for pair in \
    "W4_ENS5m_v3:$TRIALS_WORK_DIR/eval_ablation/ENS_M5Lraw_M5Lrawb025_M5Lb05_B2L_M3_fold0/calibrated_v3/nested_oof_predictions" \
    "W4_ENS5m_hyb_v3:$TRIALS_WORK_DIR/eval_ablation/ENS_M5Lraw_M5Lrawb025_M5Lb05_B2L_M3_hybrid_fold0/calibrated_v3/nested_oof_predictions" \
    "W4_M5Lrawb025_v2:$TRIALS_WORK_DIR/eval_ablation/M5_ResEncL_raw_b025_fold0/hysteresis_v2_innercv/nested_oof_predictions" \
    "W4_M5Lb05_v2:$TRIALS_WORK_DIR/eval_ablation/M5_ResEncL_b05_fold0/hysteresis_v2_innercv/nested_oof_predictions" \
    "W4_ENS2m_convex_v3:$TRIALS_WORK_DIR/eval_ablation/ENS_M5Lrawb025_M5Lb05_fold0/calibrated_v3/nested_oof_predictions"; do
    t="${pair%%:*}"
    p="${pair#*:}"
    od="$TRIALS_WORK_DIR/eval_trackb/gate_10mm/$t"
    if [[ -d "$p" && ! -f "$od/official/metrics.csv" ]]; then
      "$EVAL_PY" "$REPO_ROOT/scripts/eval_liver_gate.py" --mode gate --splits-json "$SPLITS" --fold 0 \
        --gt-dir "$GT501" --liver-dir "$LIVER_DIR" --pred-dir "$p" --dilate-mm 10.0 --out-dir "$od" || true
    fi
  done
fi

echo "========== [2] Uncrop & Evaluate Finished Track-B SSL Models (505 & 507) =========="
for sj in "$RES_SSL/Dataset505_TriALS_Venous_SSL"/*/fold_0/validation/summary.json; do
  [[ -f "$sj" ]] || continue
  vdir="$(dirname "$sj")"
  ctag="$(basename "$(dirname "$(dirname "$vdir")")")"
  eval_single_fold0 "SSL505_${ctag}" "$vdir" "$EVAL_SSL"
done

BB507="$TRIALS_WORK_DIR/nnUNet_raw/Dataset507_TriALS_LiverRaw_SSL/liver_bboxes.json"
for sj in "$RES_SSL/Dataset507_TriALS_LiverRaw_SSL"/*/fold_0/validation/summary.json; do
  [[ -f "$sj" ]] || continue
  vdir="$(dirname "$sj")"
  ctag="$(basename "$(dirname "$(dirname "$vdir")")")"
  unc="$EVAL_SSL/uncropped/DS507__${ctag}"
  if [[ ! -f "$unc/summary.json" && -f "$BB507" ]]; then
    echo "[Uncrop 507] $ctag -> $unc"
    "$EVAL_PY" "$REPO_ROOT/scripts/uncrop_predictions.py" \
      --src-dir "$vdir" --bbox-json "$BB507" --native-gt-dir "$GT501" --out-dir "$unc" || true
  fi
  eval_single_fold0 "SSL507_UNCROP_${ctag}" "$unc" "$EVAL_SSL"
done

echo "========== [3] Cross-Paradigm Track-B Super-Ensembles (Fold 0) =========="
# Auto-discover finished prob dirs (100% portal-venous-only!)
P_SSL505_CNN="$(ls -d "$RES_SSL"/Dataset505_TriALS_Venous_SSL/PretrainedTrainer_TriALS_250ep__*nnFoundationCNN*__3d_fullres/fold_0/validation 2>/dev/null | head -n 1 || true)"
P_SSL505_BLOB="$(ls -d "$RES_SSL"/Dataset505_TriALS_Venous_SSL/PretrainedTrainer_TriALS_Blob025_250ep__*nnFoundationCNN*__3d_fullres/fold_0/validation 2>/dev/null | head -n 1 || true)"
P_SSL507_CNN="$(ls -d "$EVAL_SSL"/uncropped/DS507__PretrainedTrainer_TriALS_250ep__*nnFoundationCNN*__3d_fullres 2>/dev/null | head -n 1 || true)"
P_SSL507_BLOB="$(ls -d "$EVAL_SSL"/uncropped/DS507__PretrainedTrainer_TriALS_Blob025_250ep__*nnFoundationCNN*__3d_fullres 2>/dev/null | head -n 1 || true)"
P_SSL507_BLOB50="$(ls -d "$EVAL_SSL"/uncropped/DS507__PretrainedTrainer_TriALS_Blob050_250ep__*nnFoundationCNN*__3d_fullres 2>/dev/null | head -n 1 || true)"
P_SSL507_TOPK="$(ls -d "$EVAL_SSL"/uncropped/DS507__PretrainedTrainer_TriALS_Blob025_TopK10_250ep__*nnFoundationCNN*__3d_fullres 2>/dev/null | head -n 1 || true)"
P_SSL507_VIT="$(ls -d "$EVAL_SSL"/uncropped/DS507__PretrainedTrainer_Primusx*__*nnFoundationViT*__3d_fullres 2>/dev/null | head -n 1 || true)"
P_TB503_L="$(ls -d "$TRIALS_WORK_DIR"/eval_trackb/uncropped/DS503__*ResEncUNetL* 2>/dev/null | head -n 1 || true)"
P_TB504_L="$(ls -d "$TRIALS_WORK_DIR"/eval_trackb/uncropped/DS504__*ResEncUNetL* 2>/dev/null | head -n 1 || true)"
P_A_RAW025="$RES_A/Dataset501_TriALS_Venous/nnUNetTrainer_TriALS_InstVolRaw_250ep__nnUNetResEncUNetLPlans__3d_fullres/fold_0/validation"
P_A_MW05="$RES_A/Dataset502_TriALS_Venous_MW/nnUNetTrainer_TriALS_InstVolBlob_250ep__nnUNetResEncUNetLPlans__3d_fullres/fold_0/validation"
P_A_B2L="$RES_A/Dataset501_TriALS_Venous/nnUNetTrainer_TriALS_250ep__nnUNetResEncUNetLPlans__3d_fullres/fold_0/validation"
P_A_M3="$RES_A/Dataset502_TriALS_Venous_MW/nnUNetTrainer_TriALS_InstVolBlob_250ep__nnUNetResEncUNetMPlans__3d_fullres/fold_0/validation"

# Fallback discovery for 503/504 if Job #6 wrote uncropped elsewhere
if [[ -z "$P_TB503_L" ]]; then
  sj503="$(ls "$RES_A"/Dataset503_TriALS_Venous_MW_LiverSDM/*ResEncUNetL*/fold_0/validation/summary.json 2>/dev/null | head -n 1 || true)"
  bb503="$TRIALS_WORK_DIR/nnUNet_raw/Dataset503_TriALS_Venous_MW_LiverSDM/liver_bboxes.json"
  if [[ -n "$sj503" && -f "$bb503" ]]; then
    unc="$EVAL_SUPER/uncropped/DS503_ResEncL"
    [[ -f "$unc/summary.json" ]] || "$EVAL_PY" "$REPO_ROOT/scripts/uncrop_predictions.py" --src-dir "$(dirname "$sj503")" --bbox-json "$bb503" --native-gt-dir "$GT501" --out-dir "$unc" || true
    [[ -f "$unc/summary.json" ]] && P_TB503_L="$unc"
  fi
fi
if [[ -z "$P_TB504_L" ]]; then
  sj504="$(ls "$RES_A"/Dataset504_TriALS_Venous_Raw_LiverCrop/*ResEncUNetL*/fold_0/validation/summary.json 2>/dev/null | head -n 1 || true)"
  bb504="$TRIALS_WORK_DIR/nnUNet_raw/Dataset504_TriALS_Venous_Raw_LiverCrop/liver_bboxes.json"
  if [[ -n "$sj504" && -f "$bb504" ]]; then
    unc="$EVAL_SUPER/uncropped/DS504_ResEncL"
    [[ -f "$unc/summary.json" ]] || "$EVAL_PY" "$REPO_ROOT/scripts/uncrop_predictions.py" --src-dir "$(dirname "$sj504")" --bbox-json "$bb504" --native-gt-dir "$GT501" --out-dir "$unc" || true
    [[ -f "$unc/summary.json" ]] && P_TB504_L="$unc"
  fi
fi

run_f0_ens() {
  local fusion="$1" name="$2" w_csv="$3"; shift 3
  local dirs=()
  for d in "$@"; do
    if [[ -z "$d" || ! -f "$d/summary.json" ]]; then
      echo "[SUPER-ENS $name] Missing member ($d); skipping."
      return 0
    fi
    dirs+=("$d")
  done
  local out="$EVAL_SUPER/${name}_fold0"
  local w_args=()
  if [[ -n "$w_csv" && "$w_csv" != "equal" ]]; then
    IFS=',' read -r -a w_arr <<< "$w_csv"
    w_args=(--weights "${w_arr[@]}")
  fi
  if [[ ! -f "$out/official_argmax/metrics.csv" ]]; then
    echo "[SUPER-ENS $name ($fusion, w=$w_csv)] Fusing ${#dirs[@]} models..."
    "$EVAL_PY" "$REPO_ROOT/scripts/eval_ensemble.py" \
      --prob-dirs "${dirs[@]}" "${w_args[@]}" --fusion "$fusion" \
      --splits-json "$SPLITS" --fold 0 --gt-dir "$GT501" --out-dir "$out" \
      --save-probs --workers "$EW" || true
  fi
  for preset in $ENSEMBLE_PRESETS; do
    if [[ -d "$out/probs_fused" && ! -f "$out/calibrated_${preset}/nested_oof_official_metrics/metrics.csv" ]]; then
      "$EVAL_PY" -m trials_g02.postprocess.calibrate --splits "$SPLITS" --fold 0 --inner-k 4 \
        --grid-preset "$preset" --workers "$EW" --prob-dir "$out/probs_fused" --gt-dir "$GT501" \
        --out-dir "$out/calibrated_${preset}" || true
    fi
  done
  if (( have_liver == 1 )) && [[ -d "$out/calibrated_v3/nested_oof_predictions" && ! -f "$out/gate10_v3/official/metrics.csv" ]]; then
    "$EVAL_PY" "$REPO_ROOT/scripts/eval_liver_gate.py" --mode gate --splits-json "$SPLITS" --fold 0 \
      --gt-dir "$GT501" --liver-dir "$LIVER_DIR" --pred-dir "$out/calibrated_v3/nested_oof_predictions" \
      --dilate-mm 10.0 --out-dir "$out/gate10_v3" || true
  fi
}

# Pure Liver-ROI Scratch ensemble (503 + 504)
run_f0_ens arith  "TB_503L_504L"             equal "$P_TB503_L" "$P_TB504_L"
run_f0_ens hybrid "TB_503L_504L_hyb"         equal "$P_TB503_L" "$P_TB504_L"
run_f0_ens arith  "TB_503L_504L_W4raw_W4mw"  equal "$P_TB503_L" "$P_TB504_L" "$P_A_RAW025" "$P_A_MW05"
run_f0_ens hybrid "TB_503L_504L_W4raw_W4mw_hyb" equal "$P_TB503_L" "$P_TB504_L" "$P_A_RAW025" "$P_A_MW05"

# Pure SSL nnFoundationCNN ensembles (Wave 4 + Wave 5)
run_f0_ens arith  "SSL_505_507"              equal "$P_SSL505_CNN" "$P_SSL507_CNN"
run_f0_ens arith  "SSL_507_507blob"          equal "$P_SSL507_CNN" "$P_SSL507_BLOB"
run_f0_ens arith  "SSL_505_507_507blob"      equal "$P_SSL505_CNN" "$P_SSL507_CNN" "$P_SSL507_BLOB"
run_f0_ens hybrid "SSL_505_507_507blob_hyb"  equal "$P_SSL505_CNN" "$P_SSL507_CNN" "$P_SSL507_BLOB"
run_f0_ens arith  "SSL_6m_all_cnn"           equal "$P_SSL505_CNN" "$P_SSL505_BLOB" "$P_SSL507_CNN" "$P_SSL507_BLOB" "$P_SSL507_BLOB50" "$P_SSL507_TOPK"
run_f0_ens hybrid "SSL_6m_all_cnn_hyb"       equal "$P_SSL505_CNN" "$P_SSL505_BLOB" "$P_SSL507_CNN" "$P_SSL507_BLOB" "$P_SSL507_BLOB50" "$P_SSL507_TOPK"
run_f0_ens arith  "SSL_4m_blob_suite"        equal "$P_SSL505_BLOB" "$P_SSL507_BLOB" "$P_SSL507_BLOB50" "$P_SSL507_TOPK"

# Cross-Paradigm SSL + Liver-ROI SDM/Raw
run_f0_ens arith  "SUPER_SSL3_503L_504L"     equal "$P_SSL505_CNN" "$P_SSL507_CNN" "$P_SSL507_BLOB" "$P_TB503_L" "$P_TB504_L"
run_f0_ens hybrid "SUPER_SSL3_503L_504L_hyb" equal "$P_SSL505_CNN" "$P_SSL507_CNN" "$P_SSL507_BLOB" "$P_TB503_L" "$P_TB504_L"
run_f0_ens arith  "SUPER_SSL3_503L_504L_w2"  "1.5,2.0,2.0,1.0,1.0" "$P_SSL505_CNN" "$P_SSL507_CNN" "$P_SSL507_BLOB" "$P_TB503_L" "$P_TB504_L"

# Grand Cross-Paradigm: SSL + Liver-ROI + Full-CT Wave 4a Track A
run_f0_ens arith  "SUPER_GRAND_7m"           equal "$P_SSL505_CNN" "$P_SSL507_CNN" "$P_SSL507_BLOB" "$P_TB503_L" "$P_TB504_L" "$P_A_RAW025" "$P_A_MW05"
run_f0_ens hybrid "SUPER_GRAND_7m_hyb"       equal "$P_SSL505_CNN" "$P_SSL507_CNN" "$P_SSL507_BLOB" "$P_TB503_L" "$P_TB504_L" "$P_A_RAW025" "$P_A_MW05"
run_f0_ens arith  "SUPER_GRAND_7m_wSSL"      "1.5,2.0,2.0,1.0,1.0,1.0,1.0" "$P_SSL505_CNN" "$P_SSL507_CNN" "$P_SSL507_BLOB" "$P_TB503_L" "$P_TB504_L" "$P_A_RAW025" "$P_A_MW05"

# 3-Family (CNN-Scratch + CNN-SSL + 674M-ViT-SSL) once ViT finishes!
run_f0_ens arith  "SSL507_BLOB_VIT"          equal "$P_SSL507_BLOB" "$P_SSL507_VIT"
run_f0_ens hybrid "SSL507_BLOB_VIT_hyb"      equal "$P_SSL507_BLOB" "$P_SSL507_VIT"
run_f0_ens arith  "SUPER_SSL507_SSL505_VIT"  equal "$P_SSL505_CNN" "$P_SSL507_BLOB" "$P_SSL507_VIT"
run_f0_ens arith  "SUPER_CNN_VIT_507"        equal "$P_SSL507_CNN" "$P_SSL507_BLOB" "$P_SSL507_VIT"
run_f0_ens arith  "SUPER_3FAM_8m"            equal "$P_SSL505_CNN" "$P_SSL507_CNN" "$P_SSL507_BLOB" "$P_SSL507_VIT" "$P_TB503_L" "$P_TB504_L" "$P_A_RAW025" "$P_A_MW05"
run_f0_ens hybrid "SUPER_3FAM_8m_hyb"        equal "$P_SSL505_CNN" "$P_SSL507_CNN" "$P_SSL507_BLOB" "$P_SSL507_VIT" "$P_TB503_L" "$P_TB504_L" "$P_A_RAW025" "$P_A_MW05"

echo "========== [4] Writing Ranked SUPERENS_SUMMARY.md =========="
"$EVAL_PY" - <<'PY'
import os
from pathlib import Path
from trials_g02.eval.official_eval import compute_course_ranks, parse_official_metrics_csv

work = Path(os.environ["TRIALS_WORK_DIR"])
methods = {}
for base_name in ("eval_ssl", "eval_superens", "eval_trackb"):
    bd = work / base_name
    if not bd.exists():
        continue
    for mcsv in sorted(bd.rglob("metrics.csv")):
        label = f"{base_name}/" + "/".join(mcsv.relative_to(bd).parts[:-1])
        try:
            methods[label] = parse_official_metrics_csv(mcsv)
        except Exception:
            pass

anchors = {
    "[TrackA] B0_raw": work / "eval_ablation/B0_fold0/official/metrics.csv",
    "[TrackA] B1_raw": work / "eval_ablation/B1_fold0/official/metrics.csv",
    "[TrackA] M5L_raw_b025_v2": work / "eval_ablation/M5_ResEncL_raw_b025_fold0/hysteresis_v2_innercv/nested_oof_official_metrics/metrics.csv",
    "[TrackA] M5L_b05_v2": work / "eval_ablation/M5_ResEncL_b05_fold0/hysteresis_v2_innercv/nested_oof_official_metrics/metrics.csv",
    "[TrackA] ENS_5m_v3 (#1)": work / "eval_ablation/ENS_M5Lraw_M5Lrawb025_M5Lb05_B2L_M3_fold0/calibrated_v3/nested_oof_official_metrics/metrics.csv",
}
for k, p in anchors.items():
    if p.exists():
        methods[k] = parse_official_metrics_csv(p)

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
        f"# Track-B SSL + Liver-ROI + Cross-Paradigm Super-Ensemble Summary ({len(ranked)} Fold-0 Runs)",
        "",
        "| # | Run | " + " | ".join(h for _, h in cols) + " | Mean6 | MeanRank |",
        "| ---: | :--- | " + " | ".join("---:" for _ in cols) + " | ---: | ---: |",
    ]
    for i, (name, vals) in enumerate(ranked.items(), start=1):
        m6 = sum(vals[k] for k, _ in cols) / 6.0
        lines.append(f"| {i} | `{name}` | " + " | ".join(f"{vals[k]:.4f}" for k, _ in cols) + f" | {m6:.4f} | {vals['mean_rank']:.3f} |")
    txt = "\n".join(lines) + "\n"
    print(txt)
    (work / "SUPERENS_SUMMARY.md").write_text(txt, encoding="utf-8")
PY

if (( RUN_RERANKER == 1 )); then
echo "========== [5] Leak-Free 80-Case OOF 3D CC FP Reranker Ablations =========="
for odir in "$TRIALS_WORK_DIR"/eval/*/oof_probs "$TRIALS_WORK_DIR"/eval/ENS_OOF_*/probs_fused; do
  [[ -d "$odir" ]] || continue
  (( $(ls -1 "$odir"/*.npz 2>/dev/null | wc -l || true) >= 80 )) || continue
  parent="$(dirname "$odir")"
  tag="$(basename "$parent")"
  rout="$parent/cc_reranker_80oof"
  [[ -f "$rout/reranker_summary.json" ]] && continue
  extra_args=(--ct-dir "$CT501" --ablate)
  (( have_liver == 1 )) && extra_args+=(--liver-dir "$LIVER_DIR")
  if [[ -f "$parent/ensemble_meta.json" ]]; then
    mapfile -t mdirs < <("$EVAL_PY" -c "import json; print('\n'.join(json.load(open('$parent/ensemble_meta.json'))['prob_dirs']))" 2>/dev/null || true)
    if (( ${#mdirs[@]} >= 2 )); then
      extra_args+=(--member-prob-dirs "${mdirs[@]}")
    fi
  fi
  echo "[CC-Reranker 80 OOF] Running on $tag ..."
  "$EVAL_PY" "$REPO_ROOT/scripts/eval_cc_reranker.py" \
    --prob-dir "$odir" --gt-dir "$GT501" --splits-json "$SPLITS" \
    --tau-grow 0.25 --min-seed 0.45 "${extra_args[@]}" --out-dir "$rout" || true
done
fi
echo "========== [EVAL SSL & SUPERENS DONE] $(date -u '+%Y-%m-%d %H:%M:%S UTC') =========="
