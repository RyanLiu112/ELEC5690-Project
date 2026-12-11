#!/usr/bin/env bash
# 100% Pure From-Scratch 80-Case 5-Fold OOF & Cross-Center LOCO Master Evaluator.
#
# STRICT COMPLIANCE: Zero external datasets, zero pretrained weights, zero TotalSegmentator.
# Strictly portal-venous-phase CT (Dataset501 Raw HU & Dataset502 3-ch Multi-Window) + LOCO (511/512).
# Safe to run anytime (standalone, idempotent, zero dependency on incomplete future waves).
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
EW="${EVAL_WORKERS:-16}"
RUN_RERANKER="${RUN_RERANKER:-1}"
PRESETS="${PRESETS:-v3}"

GT501="$nnUNet_raw/Dataset501_TriALS_Venous/labelsTr"
CT501="$nnUNet_raw/Dataset501_TriALS_Venous/imagesTr"
SPLITS="$REPO_ROOT/artifacts/splits_5fold.json"
SPLITS_LOCO="$REPO_ROOT/artifacts/splits_loco_egypt2china.json"
RES="$TRIALS_WORK_DIR/nnUNet_results"

echo "========== [PURE FROM-SCRATCH 80-CASE MASTER EVAL START] $(date -u '+%Y-%m-%d %H:%M:%S UTC') | EW=$EW =========="

# ------------------------------------------------------------------
# 1. Pool & evaluate ALL completed 5-fold pure from-scratch models
# ------------------------------------------------------------------
SCRATCH_MODELS=(
  B1
  M3
  M5_ResEncL_raw_b025
  M5_ResEncL_b05
  M5_ResEncL_raw_b025_500ep
  M5_ResEncL_b05_500ep
  B2_ResEncL
  B2_ResEncL_500ep
  M5_ResEncXL_raw_b025
  M5_ResEncXL_raw_b025_500ep
  M5_ResEncL_raw_topk10
  M5_ResEncL_mw_topk10
  C1_LowRes_raw_b025
)

for tag in "${SCRATCH_MODELS[@]}"; do
  read -r ds_name plans cfg trainer < <(
    "$EVAL_PY" -c "
import json
d = json.load(open('$REPO_ROOT/configs/experiments.json'))['experiments'].get('$tag')
if d: print(d['dataset_name'], d['plans'], d['config'], d['trainer'])
" 2>/dev/null || true
  )
  [[ -n "${ds_name:-}" ]] || continue
  mdir="$RES/$ds_name/${trainer}__${plans}__${cfg}"
  if [[ "$tag" == "C1_LowRes_raw_b025" && ! -d "$mdir/fold_0/validation" ]]; then
    for alt_p in nnUNetResEncUNetLPlans nnUNetResEncUNetMPlans nnUNetPlans; do
      if [[ -d "$RES/$ds_name/${trainer}__${alt_p}__${cfg}/fold_0/validation" ]]; then
        mdir="$RES/$ds_name/${trainer}__${alt_p}__${cfg}"
        break
      fi
    done
  fi
  ok=1
  for fold in 0 1 2 3 4; do
    vdir="$mdir/fold_${fold}/validation"
    if [[ ! -f "$vdir/summary.json" ]] || (( $(ls -1 "$vdir"/TriALS-*.npz 2>/dev/null | wc -l || true) < 16 )); then
      ok=0; break
    fi
  done
  (( ok == 1 )) || continue

  od="$TRIALS_WORK_DIR/eval/$tag"
  mkdir -p "$od/oof_raw_preds" "$od/oof_probs"
  for fold in 0 1 2 3 4; do
    vdir="$mdir/fold_${fold}/validation"
    for f in "$vdir"/TriALS-*.nii.gz; do
      [[ -e "$f" && ! -e "$od/oof_raw_preds/$(basename "$f")" ]] && ln -s "$f" "$od/oof_raw_preds/$(basename "$f")" || true
    done
    for f in "$vdir"/TriALS-*.npz; do
      [[ -e "$f" && ! -e "$od/oof_probs/$(basename "$f")" ]] && ln -s "$f" "$od/oof_probs/$(basename "$f")" || true
    done
  done

  if [[ ! -f "$od/official_raw/metrics.csv" ]]; then
    echo "[80-OOF $tag] Official raw argmax evaluation..."
    "$EVAL_PY" -m trials_g02.eval.official_eval --splits-json "$SPLITS" \
      --pred-dir "$od/oof_raw_preds" --gt-dir "$GT501" --metrics-dir "$od/official_raw" || true
    "$EVAL_PY" -m trials_g02.eval.diagnostics --splits-json "$SPLITS" \
      --pred-dir "$od/oof_raw_preds" --gt-dir "$GT501" --out-dir "$od/diagnostics_raw" || true
  fi
  for preset in $PRESETS; do
    if [[ ! -f "$od/calibrated_${preset}/nested_oof_official_metrics/metrics.csv" ]]; then
      echo "[80-OOF $tag] Nested 5-fold 3D Hysteresis ($preset, workers=$EW)..."
      "$EVAL_PY" -m trials_g02.postprocess.calibrate --splits "$SPLITS" --grid-preset "$preset" \
        --workers "$EW" --prob-dir "$od/oof_probs" --gt-dir "$GT501" --out-dir "$od/calibrated_${preset}" || true
      "$EVAL_PY" -m trials_g02.eval.diagnostics --splits-json "$SPLITS" \
        --pred-dir "$od/calibrated_${preset}/nested_oof_predictions" \
        --gt-dir "$GT501" --out-dir "$od/diagnostics_${preset}" || true
    fi
  done
done

# ------------------------------------------------------------------
# 2. Pure From-Scratch Multi-Model 80-Case Ensembles (parallelized!)
# ------------------------------------------------------------------
MAX_PAR_ENS="${MAX_PAR_ENS:-4}"
EW_ENS="${EW_ENS:-$(( EW / MAX_PAR_ENS ))}"
if (( EW_ENS < 4 )); then EW_ENS=4; fi
ENS_PIDS=()

wait_ens_slot() {
  while (( ${#ENS_PIDS[@]} >= MAX_PAR_ENS )); do
    local next=()
    for p in "${ENS_PIDS[@]}"; do
      if kill -0 "$p" 2>/dev/null; then next+=("$p"); fi
    done
    ENS_PIDS=("${next[@]}")
    if (( ${#ENS_PIDS[@]} >= MAX_PAR_ENS )); then sleep 5; fi
  done
}

run_scratch_ens() {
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
  # Skip launching a worker if already 100% complete
  local need=0
  if [[ ! -f "$out/official_argmax/metrics.csv" ]]; then need=1; fi
  for preset in $PRESETS; do
    if [[ ! -f "$out/calibrated_${preset}/nested_oof_official_metrics/metrics.csv" ]]; then need=1; fi
  done
  if (( need == 0 )); then return 0; fi

  wait_ens_slot
  local w_args=()
  if [[ -n "$w_csv" && "$w_csv" != "equal" ]]; then
    IFS=',' read -r -a w_arr <<< "$w_csv"
    w_args=(--weights "${w_arr[@]}")
  fi
  (
    if [[ ! -f "$out/official_argmax/metrics.csv" ]]; then
      echo "[80-OOF-ENS $name ($fusion, w=$w_csv, par=$MAX_PAR_ENS)] Fusing ${#dirs[@]} models: $*"
      "$EVAL_PY" "$REPO_ROOT/scripts/eval_ensemble.py" \
        --prob-dirs "${dirs[@]}" "${w_args[@]}" --fusion "$fusion" \
        --splits-json "$SPLITS" --gt-dir "$GT501" --out-dir "$out" \
        --save-probs --workers "$EW_ENS" || true
    fi
    for preset in $PRESETS; do
      if [[ -d "$out/probs_fused" && ! -f "$out/calibrated_${preset}/nested_oof_official_metrics/metrics.csv" ]]; then
        echo "[80-OOF-ENS $name] Nested 5-fold 3D Hysteresis ($preset, workers=$EW_ENS)..."
        "$EVAL_PY" -m trials_g02.postprocess.calibrate --splits "$SPLITS" --grid-preset "$preset" \
          --workers "$EW_ENS" --prob-dir "$out/probs_fused" --gt-dir "$GT501" --out-dir "$out/calibrated_${preset}" || true
        "$EVAL_PY" -m trials_g02.eval.diagnostics --splits-json "$SPLITS" \
          --pred-dir "$out/calibrated_${preset}/nested_oof_predictions" \
          --gt-dir "$GT501" --out-dir "$out/diagnostics_${preset}" || true
      fi
    done
    echo "[80-OOF-ENS $name] COMPLETE!"
  ) &
  ENS_PIDS+=($!)
}

# 250-epoch pure from-scratch ensembles (immediately ready!)
run_scratch_ens arith  "B1_M3"                        equal B1 M3
run_scratch_ens arith  "M5Lrawb025_M3"                equal M5_ResEncL_raw_b025 M3
run_scratch_ens arith  "M5Lrawb025_M5Lb05"            equal M5_ResEncL_raw_b025 M5_ResEncL_b05
run_scratch_ens hybrid "M5Lrawb025_M5Lb05_hybrid"     equal M5_ResEncL_raw_b025 M5_ResEncL_b05
run_scratch_ens arith  "M5Lrawb025_M5Lb05_M3"         equal M5_ResEncL_raw_b025 M5_ResEncL_b05 M3
run_scratch_ens hybrid "M5Lrawb025_M5Lb05_M3_hybrid"  equal M5_ResEncL_raw_b025 M5_ResEncL_b05 M3
run_scratch_ens arith  "TrackA_4m_B1_M3_M5raw_M5mw"   equal B1 M3 M5_ResEncL_raw_b025 M5_ResEncL_b05
run_scratch_ens hybrid "TrackA_4m_B1_M3_M5raw_M5mw_hyb" equal B1 M3 M5_ResEncL_raw_b025 M5_ResEncL_b05

# 500-epoch & Multi-FOV pure from-scratch ensembles (auto-activate as models finish!)
if (( ${RUN_500EP_MIXED_250:-0} == 1 )); then
  run_scratch_ens arith  "M5Lraw500_M5Lb05_250"         equal M5_ResEncL_raw_b025_500ep M5_ResEncL_b05
  run_scratch_ens hybrid "M5Lraw500_M5Lb05_250_hyb"     equal M5_ResEncL_raw_b025_500ep M5_ResEncL_b05
  run_scratch_ens arith  "M5Lraw500_M5Lb05_250_M3"      equal M5_ResEncL_raw_b025_500ep M5_ResEncL_b05 M3
fi
run_scratch_ens arith  "M5Lraw500_M5Lmw500"           equal M5_ResEncL_raw_b025_500ep M5_ResEncL_b05_500ep
run_scratch_ens hybrid "M5Lraw500_M5Lmw500_hyb"       equal M5_ResEncL_raw_b025_500ep M5_ResEncL_b05_500ep
run_scratch_ens arith  "M5Lraw500_M5Lmw500_M3"        equal M5_ResEncL_raw_b025_500ep M5_ResEncL_b05_500ep M3
run_scratch_ens arith  "SCRATCH_LowRes_L500_MW500"    equal C1_LowRes_raw_b025 M5_ResEncL_raw_b025_500ep M5_ResEncL_b05_500ep
run_scratch_ens hybrid "SCRATCH_LowRes_L500_MW500_hyb" equal C1_LowRes_raw_b025 M5_ResEncL_raw_b025_500ep M5_ResEncL_b05_500ep
run_scratch_ens arith  "SCRATCH_LowRes_L500_MW500_w"  "0.25,0.375,0.375" C1_LowRes_raw_b025 M5_ResEncL_raw_b025_500ep M5_ResEncL_b05_500ep
run_scratch_ens arith  "SCRATCH_LowRes_L500_MW500_M3" equal C1_LowRes_raw_b025 M5_ResEncL_raw_b025_500ep M5_ResEncL_b05_500ep M3
if (( ${RUN_EXTRA_ENS:-0} == 1 )); then
  run_scratch_ens hybrid "M5Lraw500_M5Lmw500_M3_hyb"    equal M5_ResEncL_raw_b025_500ep M5_ResEncL_b05_500ep M3
  run_scratch_ens arith  "M5Lraw500_M5Lmw500_M3_B1"     equal M5_ResEncL_raw_b025_500ep M5_ResEncL_b05_500ep M3 B1
  run_scratch_ens arith  "SCRATCH_LowRes_L500_MW500_250s" "0.20,0.30,0.30,0.10,0.10" C1_LowRes_raw_b025 M5_ResEncL_raw_b025_500ep M5_ResEncL_b05_500ep M5_ResEncL_raw_b025 M5_ResEncL_b05
fi

for p in "${ENS_PIDS[@]}"; do wait "$p" || true; done
echo "[80-OOF-ENS] All pending parallel ensembles finished!"

# ------------------------------------------------------------------
# 3. Cross-Center LOCO OOD (Egypt 60 -> China 20, 100% Pure From-Scratch!)
# ------------------------------------------------------------------
for loco_spec in \
  "LOCO_B1:$RES/Dataset502_TriALS_Venous_MW/nnUNetTrainer_TriALS_250ep__nnUNetPlans__3d_fullres/fold_0/validation:$RES/Dataset512_TriALS_Venous_MW_LOCO/nnUNetTrainer_TriALS_250ep__nnUNetPlans__3d_fullres/fold_0/validation" \
  "LOCO_M3:$RES/Dataset502_TriALS_Venous_MW/nnUNetTrainer_TriALS_InstVolBlob_250ep__nnUNetResEncUNetMPlans__3d_fullres/fold_0/validation:$RES/Dataset512_TriALS_Venous_MW_LOCO/nnUNetTrainer_TriALS_InstVolBlob_250ep__nnUNetResEncUNetMPlans__3d_fullres/fold_0/validation" \
  "LOCO_M5L_raw:$RES/Dataset501_TriALS_Venous/nnUNetTrainer_TriALS_InstVolRaw_250ep__nnUNetResEncUNetLPlans__3d_fullres/fold_0/validation:$RES/Dataset511_TriALS_Venous_LOCO/nnUNetTrainer_TriALS_InstVolRaw_250ep__nnUNetResEncUNetLPlans__3d_fullres/fold_0/validation" \
  "LOCO_M5L_mw:$RES/Dataset502_TriALS_Venous_MW/nnUNetTrainer_TriALS_InstVolBlob_250ep__nnUNetResEncUNetLPlans__3d_fullres/fold_0/validation:$RES/Dataset512_TriALS_Venous_MW_LOCO/nnUNetTrainer_TriALS_InstVolBlob_250ep__nnUNetResEncUNetLPlans__3d_fullres/fold_0/validation" \
  "LOCO_ENS_M5Lraw_M5Lmw_arith:$TRIALS_WORK_DIR/eval_loco/LOCO_ENS_M5Lraw_M5Lmw_arith/src_f0/probs_fused:$TRIALS_WORK_DIR/eval_loco/LOCO_ENS_M5Lraw_M5Lmw_arith/official_raw/probs_fused" \
  "LOCO_ENS_M5Lraw_M5Lmw_hybrid:$TRIALS_WORK_DIR/eval_loco/LOCO_ENS_M5Lraw_M5Lmw_hybrid/src_f0/probs_fused:$TRIALS_WORK_DIR/eval_loco/LOCO_ENS_M5Lraw_M5Lmw_hybrid/official_raw/probs_fused"; do
  IFS=':' read -r ltag lsrc lloco <<< "$loco_spec"
  if [[ -f "$lloco/summary.json" || $(ls -1 "$lloco"/TriALS-*.npz 2>/dev/null | wc -l || true) -ge 20 ]]; then
    lob="$TRIALS_WORK_DIR/eval_loco/$ltag"
    if [[ ! -f "$lob/official_raw/metrics.csv" && ! -f "$lob/official_raw/official_argmax/metrics.csv" ]]; then
      "$EVAL_PY" -m trials_g02.eval.official_eval --splits-json "$SPLITS_LOCO" --fold 0 \
        --pred-dir "$lloco" --gt-dir "$GT501" --metrics-dir "$lob/official_raw" || true
    fi
    if [[ -f "$lsrc/summary.json" || $(ls -1 "$lsrc"/TriALS-*.npz 2>/dev/null | wc -l || true) -ge 16 ]]; then
      for preset in v2 v3; do
        tdir="$lob/zeroshot_hyst_${preset}"
        if [[ ! -f "$tdir/metrics.csv" ]]; then
          echo "[$ltag] Zero-shot Egypt->China Hysteresis ($preset)..."
          "$EVAL_PY" "$REPO_ROOT/scripts/eval_loco_transfer.py" \
            --source-prob-dir "$lsrc" --loco-prob-dir "$lloco" \
            --splits-5fold "$SPLITS" --splits-loco "$SPLITS_LOCO" \
            --gt-dir "$GT501" --grid-preset "$preset" --workers "$EW" --out-dir "$tdir" || true
        fi
      done
    fi
    for sub in "RAW:$lob/official_raw/metrics.csv" "ZS_V2:$lob/zeroshot_hyst_v2/metrics.csv" "ZS_V3:$lob/zeroshot_hyst_v3/metrics.csv"; do
      lbl="${sub%%:*}"; fp="${sub#*:}"
      if [[ -f "$fp" ]]; then echo ">>> [$ltag | $lbl]"; cat "$fp"; fi
    done
  fi
done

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

if cands:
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

# ------------------------------------------------------------------
# 4. Pure From-Scratch Summary & Paired Stats Publisher
# ------------------------------------------------------------------
publish_scratch_tables() {
  local phase="$1"
  local REF_B1="$TRIALS_WORK_DIR/eval/B1/official_raw"
  if [[ -f "$REF_B1/per_case_metrics.csv" ]]; then
    local cands=() names=()
    while IFS= read -r pcsv; do
      local d; d="$(dirname "$pcsv")"
      if [[ "$d" == "$REF_B1" ]]; then continue; fi
      if (( $(wc -l < "$pcsv") < 80 )); then continue; fi
      local rel="${d#$TRIALS_WORK_DIR/eval/}"
      # STRICTLY exclude any legacy SSL / GATE10 / TrackB / pretrained / liver dirs on ByteNAS!
      local rel_lc; rel_lc="$(printf '%s' "$rel" | tr '[:upper:]' '[:lower:]')"
      if [[ "$rel_lc" == *ssl* || "$rel_lc" == *gate10* || "$rel_lc" == *grand80* || "$rel_lc" == *trackb* || "$rel_lc" == *tb50* || "$rel_lc" == *liver* || "$rel_lc" == *pretrain* || "$rel_lc" == *foundation* || "$rel_lc" == *totalseg* ]]; then
        continue
      fi
      names+=("$rel")
      cands+=("$d")
    done < <(find "$TRIALS_WORK_DIR/eval" -name per_case_metrics.csv | sort)
    if (( ${#cands[@]} > 0 )); then
      echo ">>> [PURE FROM-SCRATCH PAIRED STATS ($phase) VS B1_raw_80oof]:"
      "$EVAL_PY" "$REPO_ROOT/scripts/eval_oof_compare.py" \
        --ref "$REF_B1" --ref-name "B1_raw_80oof" \
        --cands "${cands[@]}" --cand-names "${names[@]}" \
        --out-json "$TRIALS_WORK_DIR/eval/paired_stats_scratch_vs_B1raw.json" || true
    fi
  fi

  "$EVAL_PY" - "$phase" <<'PY'
import json, os, sys
from pathlib import Path
from trials_g02.eval.diagnostics import run_diagnostics
from trials_g02.eval.official_eval import compute_course_ranks, parse_official_metrics_csv

phase = sys.argv[1]
work = Path(os.environ["TRIALS_WORK_DIR"])
eval_root = work / "eval"
BANNED = ("ssl", "gate10", "grand80", "trackb", "tb50", "liver", "pretrain", "foundation", "totalseg")
cols = [
    ("lesion_dice_per_case", "Dice/c"),
    ("lesion_dice", "LesDice"),
    ("lesion_precision", "Prec>.5"),
    ("lesion_precision_greater_zero", "Prec>0"),
    ("lesion_recall", "Rec>.5"),
    ("lesion_recall_greater_zero", "Rec>0"),
]

m80 = {}
for mcsv in sorted(eval_root.rglob("metrics.csv")):
    rel = "/".join(mcsv.relative_to(eval_root).parts[:-1])
    rel_lc = rel.lower()
    if any(b in rel_lc for b in BANNED):
        continue
    pcsv = mcsv.parent / "per_case_metrics.csv"
    if pcsv.exists() and sum(1 for _ in pcsv.open("r", encoding="utf-8")) < 80:
        continue
    try:
        m80[rel] = parse_official_metrics_csv(mcsv)
    except Exception:
        pass

if not m80:
    print("No 80-case pure from-scratch metrics found yet.")
    sys.exit(0)

ranked = compute_course_ranks(m80)
lines = [
    f"# 100% Pure From-Scratch 80-Case 5-Fold OOF Summary ({len(ranked)} Runs | {phase} | 183 Lesions, 6/6 Empty Scans)",
    "",
    "| # | Run | " + " | ".join(h for _, h in cols) + " | Mean6 | MeanRank |",
    "| ---: | :--- | " + " | ".join("---:" for _ in cols) + " | ---: | ---: |",
]
for i, (name, vals) in enumerate(ranked.items(), start=1):
    m6 = sum(vals[k] for k, _ in cols) / 6.0
    lines.append(f"| {i} | `{name}` | " + " | ".join(f"{vals[k]:.4f}" for k, _ in cols) + f" | {m6:.4f} | {vals['mean_rank']:.3f} |")
txt = "\n".join(lines) + "\n"
(work / "OOF80_SCRATCH_SUMMARY.md").write_text(txt, encoding="utf-8")
print(txt)

# Print stratified diagnostics (China vs Egypt + lesion size bins) + deploy params for top 10 + key anchors
splits = json.loads(Path(os.environ["REPO_ROOT"], "artifacts/splits_5fold.json").read_text(encoding="utf-8"))
all_cids = [c for s in splits for c in s["val"]]
gt_dir = Path(os.environ["nnUNet_raw"]) / "Dataset501_TriALS_Venous/labelsTr"
diag_keys = list(ranked.keys())[:10]
for extra_k in (
    "B1/official_raw",
    "B1/calibrated_v3/nested_oof_official_metrics",
    "M3/calibrated_v3/nested_oof_official_metrics",
    "M5_ResEncL_raw_b025/calibrated_v3/nested_oof_official_metrics",
    "M5_ResEncL_b05/calibrated_v3/nested_oof_official_metrics",
):
    if extra_k in m80 and extra_k not in diag_keys:
        diag_keys.append(extra_k)

print(f">>> [PURE FROM-SCRATCH STRATIFIED DIAGNOSTICS & DEPLOY PARAMS ({phase})]:")
for key in diag_keys:
    mdir = eval_root / key
    pdir = None
    for cand_p in (
        mdir.parent / "nested_oof_predictions",
        mdir.parent / "oof_raw_preds",
        mdir.parent / "preds_argmax",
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
        ch = d.get("by_center", {}).get("china", d.get("by_center", {}).get("China", {}))
        eg = d.get("by_center", {}).get("egypt", d.get("by_center", {}).get("Egypt", {}))
        sz = d.get("size_stratified_recall", {})
        sz_str = " | ".join(
            f"{b}:R.5={sz[b]['recall_iou_gt05']:.3f}/R0={sz[b]['recall_iou_gt0']:.3f}"
            for b in ("<100", "100-1k", "1k-10k", ">=10k") if b in sz
        )
        print(
            f"  - `{key}` | CN(n={ch.get('n_cases',0)}): D={ch.get('mean_case_dice',0):.4f}, P.5={ch.get('prec_gt05',0):.4f}, R.5={ch.get('rec_gt05',0):.4f} "
            f"| EG(n={eg.get('n_cases',0)}): D={eg.get('mean_case_dice',0):.4f}, P.5={eg.get('prec_gt05',0):.4f}, R.5={eg.get('rec_gt05',0):.4f} "
            f"| {sz_str}"
        )
    bp = mdir.parent / "best_postprocess.json"
    if bp.exists():
        print(f"    best_postprocess: {bp.read_text(encoding='utf-8').strip()}")
PY
}

publish_scratch_tables "PRE_RERANKER"

# ------------------------------------------------------------------
# 5. Pure From-Scratch Consensus + Deterministic CT-Physics CC Reranker
# ------------------------------------------------------------------
if (( RUN_RERANKER == 1 )); then
  RERANK_TARGETS=(
    ENS_OOF_SCRATCH_LowRes_L500_MW500_w
    ENS_OOF_SCRATCH_LowRes_L500_MW500
    ENS_OOF_M5Lraw500_M5Lmw500
    ENS_OOF_M5Lraw500_M5Lmw500_M3
    ENS_OOF_SCRATCH_LowRes_L500_MW500_M3
    ENS_OOF_TrackA_4m_B1_M3_M5raw_M5mw
    ENS_OOF_M5Lrawb025_M5Lb05_M3
    ENS_OOF_M5Lrawb025_M5Lb05
    M5_ResEncL_raw_b025_500ep
    M5_ResEncL_b05_500ep
  )
  MAX_PAR_RERANK="${MAX_PAR_RERANK:-4}"
  RR_PIDS=()
  for tag in "${RERANK_TARGETS[@]}"; do
    parent="$TRIALS_WORK_DIR/eval/$tag"
    odir="$parent/oof_probs"
    [[ -d "$odir" ]] || odir="$parent/probs_fused"
    [[ -d "$odir" ]] || continue
    (( $(ls -1 "$odir"/TriALS-*.npz 2>/dev/null | wc -l || true) >= 80 )) || continue
    rout="$parent/cc_reranker_scratch_80oof"
    if [[ -f "$rout/reranker_summary.json" ]]; then continue; fi
    while (( ${#RR_PIDS[@]} >= MAX_PAR_RERANK )); do
      next=()
      for p in "${RR_PIDS[@]}"; do
        if kill -0 "$p" 2>/dev/null; then next+=("$p"); fi
      done
      RR_PIDS=("${next[@]}")
      if (( ${#RR_PIDS[@]} >= MAX_PAR_RERANK )); then sleep 5; fi
    done
    (
      extra=(--ct-dir "$CT501" --ablate)
      if [[ -f "$parent/ensemble_meta.json" ]]; then
        mapfile -t mdirs < <("$EVAL_PY" -c "import json; print('\n'.join(json.load(open('$parent/ensemble_meta.json'))['prob_dirs']))" 2>/dev/null || true)
        if (( ${#mdirs[@]} >= 2 )); then
          extra+=(--member-prob-dirs "${mdirs[@]}")
        fi
      fi
      echo "[80-OOF Pure-Scratch CC-Reranker] Running on $tag ..."
      "$EVAL_PY" "$REPO_ROOT/scripts/eval_cc_reranker.py" \
        --prob-dir "$odir" --gt-dir "$GT501" --splits-json "$SPLITS" \
        --tau-grow 0.25 --min-seed 0.45 "${extra[@]}" --out-dir "$rout" || true
      echo "[80-OOF Pure-Scratch CC-Reranker] DONE: $tag"
    ) &
    RR_PIDS+=($!)
  done
  for p in "${RR_PIDS[@]}"; do wait "$p" || true; done
  publish_scratch_tables "POST_RERANKER"
fi

echo "========== [PURE FROM-SCRATCH 80-CASE MASTER EVAL DONE] $(date -u '+%Y-%m-%d %H:%M:%S UTC') =========="
