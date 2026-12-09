#!/usr/bin/env bash
# Multi-GPU (up to 4x1-GPU parallel) launcher with per-GPU log files & clean stdout heartbeat.
# Usage examples:
#   bash scripts/run_4gpu_stage.sh prep_and_smoke
#   bash scripts/run_4gpu_stage.sh ablation_all      # prep -> smoke -> Wave1(B0,B1,M1,M2a) -> Wave2(M2b,M3,LOCO_B1,LOCO_M3)
#   bash scripts/run_4gpu_stage.sh wave1             # B0, B1, M1, M2a (Fold 0, 250ep)
#   bash scripts/run_4gpu_stage.sh wave2             # M2b, M3 (Fold 0, 250ep) + LOCO B1 + LOCO M3
#   bash scripts/run_4gpu_stage.sh custom "cmd0" "cmd1" "cmd2" "cmd3"
set -euo pipefail

STAGE="${1:-prep_and_smoke}"
shift || true

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "$SCRIPT_DIR/merlin_bootstrap.sh"

LOG_DIR="$TRIALS_WORK_DIR/logs"
mkdir -p "$LOG_DIR"

verify_env_and_trainers() {
  echo "========== [VERIFY] Dataset, unit tests & custom trainer discovery =========="
  echo "TRIALS_DATA_DIR=$TRIALS_DATA_DIR"
  ls -la "$TRIALS_DATA_DIR"
  echo "imagesTr count: $(ls -1 "$TRIALS_DATA_DIR/imagesTr" | wc -l)"
  echo "labelsTr count: $(ls -1 "$TRIALS_DATA_DIR/labelsTr" | wc -l)"

  python -m unittest discover -s "$REPO_ROOT/tests" -v

  python -c "
import nnunetv2
from nnunetv2.utilities.find_class_by_name import recursive_find_python_class
from os.path import join
trainers = [
    'nnUNetTrainer_TriALS_250ep',
    'nnUNetTrainer_TriALS_500ep',
    'nnUNetTrainer_TriALS_OODAug_250ep',
    'nnUNetTrainer_TriALS_InstUniform_250ep',
    'nnUNetTrainer_TriALS_InstVol_250ep',
    'nnUNetTrainer_TriALS_InstVolBlob_250ep',
    'nnUNetTrainer_TriALS_InstVolBlob_500ep',
]
base = join(nnunetv2.__path__[0], 'training', 'nnUNetTrainer')
for t in trainers:
    cls = recursive_find_python_class(base, t, current_module='nnunetv2.training.nnUNetTrainer')
    assert cls is not None, f'Trainer not found: {t}'
    print('  [OK] Trainer discovered:', t, '->', cls)
"
  echo "========== [VERIFY OK] =========="
}

run_prep() {
  echo "========== [PREP] Running 02_prepare_nnunet.sh both =========="
  local ncpu
  ncpu="$(nproc)"
  export PREP_WORKERS="${PREP_WORKERS:-$(( ncpu > 24 ? 24 : ncpu ))}"
  export NNUNET_NP_RAW="${NNUNET_NP_RAW:-$(( ncpu > 16 ? 16 : ncpu ))}"
  export NNUNET_NP_MW="${NNUNET_NP_MW:-$(( ncpu > 12 ? 12 : ncpu ))}"
  bash "$REPO_ROOT/scripts/02_prepare_nnunet.sh" both
  echo "========== [PREP OK] =========="
}

smoke_test_trainers() {
  echo "========== [SMOKE] Instantiating M3 trainer & testing 1 train+val batch on GPU 0 =========="
  CUDA_VISIBLE_DEVICES=0 nnUNet_compile=false nnUNet_n_proc_DA=0 python -c "
import inspect, os, torch
from pathlib import Path
from batchgenerators.utilities.file_and_folder_operations import load_json
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
from nnunetv2.training.dataloading.data_loader import nnUNetDataLoader
from trials_g02.nnunet_ext.trainers.nnUNetTrainer_TriALS import (
    nnUNetTrainer_TriALS_InstVolBlob_250ep,
)
try:
    prep = Path(os.environ['nnUNet_preprocessed'])
    ds502 = prep / 'Dataset502_TriALS_Venous_MW'
    plans = load_json(str(ds502 / 'nnUNetResEncUNetMPlans.json'))
    plans['continue_training'] = False
    ds_json = load_json(str(ds502 / 'dataset.json'))
    tr = nnUNetTrainer_TriALS_InstVolBlob_250ep(plans, '3d_fullres', 0, ds_json, device=torch.device('cuda'))
    tr.initialize()
    dl_tr, dl_val = tr.get_dataloaders()
    tr.network.train()
    batch = next(dl_tr)
    out = tr.train_step(batch)
    for _ in range(3):
        _ = next(dl_tr)
    inst_cnt = getattr(dl_tr.data_loader, 'instance_sampled_count', -1)
    print('M3 train_step loss:', float(out['loss']), '| instance_sampled_count (after 5 batches):', inst_cnt, flush=True)
    assert inst_cnt > 0, f'InstanceAwareNNUNetDataLoader did NOT fire! count={inst_cnt}'
    tr.network.eval()
    val_batch = next(dl_val)
    vout = tr.validation_step(val_batch)
    print('M3 validation_step loss:', float(vout['loss']), flush=True)
    print('[SMOKE OK] Full M3 (OOD aug + inv_sqrt_vol instance sampling + ROI Blob Loss + ResEnc-M) passed on B40!', flush=True)
except Exception:
    print('DEBUG nnUNetTrainer.__init__:', inspect.signature(nnUNetTrainer.__init__))
    print('DEBUG get_training_transforms:', inspect.signature(nnUNetTrainer.get_training_transforms))
    print('DEBUG get_validation_transforms:', inspect.signature(nnUNetTrainer.get_validation_transforms))
    print('DEBUG nnUNetDataLoader.get_bbox:', inspect.signature(nnUNetDataLoader.get_bbox))
    print('DEBUG nnUNetTrainer.get_dataloaders src:\n', inspect.getsource(nnUNetTrainer.get_dataloaders)[:2500])
    raise
"
}

run_parallel_4gpu() {
  local wave_name="$1"
  shift
  local cmds=("$@")
  local ngpu
  ngpu="$(python -c "import torch; print(torch.cuda.device_count())")"
  local ncpu
  ncpu="$(nproc)"
  local da_per_gpu=$(( ncpu / (${#cmds[@]} > 0 ? ${#cmds[@]} : 1) - 2 ))
  if (( da_per_gpu < 4 )); then da_per_gpu=4; fi
  if (( da_per_gpu > 16 )); then da_per_gpu=16; fi
  export nnUNet_n_proc_DA="$da_per_gpu"
  export OMP_NUM_THREADS=4
  export MKL_NUM_THREADS=4

  echo "========== [WAVE: $wave_name] Launching ${#cmds[@]} jobs on $ngpu GPUs (nnUNet_n_proc_DA=$da_per_gpu) =========="
  local pids=()
  local logs=()
  local ts
  ts="$(date -u '+%Y%m%d_%H%M%S')"

  for i in "${!cmds[@]}"; do
    local gpu_id=$(( i % (ngpu > 0 ? ngpu : 1) ))
    local log_file="$LOG_DIR/${wave_name}_slot${i}_gpu${gpu_id}_${ts}.log"
    logs+=("$log_file")
    echo "  -> slot $i | GPU $gpu_id | log: $log_file | cmd: ${cmds[$i]}"
    (
      export CUDA_VISIBLE_DEVICES="$gpu_id"
      export nnUNet_compile=false
      eval "${cmds[$i]}"
    ) >"$log_file" 2>&1 &
    pids+=("$!")
  done

  # Heartbeat monitor loop until all workers finish
  while true; do
    local alive=0
    for pid in "${pids[@]}"; do
      if kill -0 "$pid" 2>/dev/null; then
        alive=$((alive + 1))
      fi
    done
    echo "--- [HEARTBEAT $(date -u '+%H:%M:%S UTC') | $wave_name | alive=$alive/${#pids[@]}] ---"
    nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.total,temperature.gpu --format=csv,noheader 2>/dev/null || true
    for i in "${!logs[@]}"; do
      local status="DONE"
      if kill -0 "${pids[$i]}" 2>/dev/null; then status="RUN "; fi
      local last_line
      last_line="$(grep -E "Epoch |train_loss|Pseudo dice|Ablation|LOCO|lesion_dice|ERROR|Error|Traceback|Exception|Completed|already finished" "${logs[$i]}" 2>/dev/null | tail -n 2 | tr '\n' ' ' | cut -c1-220 || true)"
      [[ -z "$last_line" ]] && last_line="$(tail -n 1 "${logs[$i]}" 2>/dev/null | cut -c1-220 || true)"
      echo "  [slot $i $status] $last_line"
    done
    (( alive == 0 )) && break
    sleep 120
  done

  local failed=0
  for i in "${!pids[@]}"; do
    if ! wait "${pids[$i]}"; then
      echo "!!! [WAVE: $wave_name] slot $i FAILED! Tail of ${logs[$i]}:"
      tail -n 60 "${logs[$i]}" || true
      failed=$((failed + 1))
    else
      echo "+++ [WAVE: $wave_name] slot $i SUCCEEDED (${logs[$i]})"
    fi
  done

  echo "========== [WAVE: $wave_name COMPLETE | failed=$failed] =========="
  python "$REPO_ROOT/scripts/summarize_results.py" --work-dir "$TRIALS_WORK_DIR" || true
  return "$failed"
}

case "$STAGE" in
  prep_and_smoke)
    verify_env_and_trainers
    run_prep
    smoke_test_trainers
    ;;
  wave1)
    run_parallel_4gpu "wave1_ablation" \
      "bash '$REPO_ROOT/scripts/03_run_ablation.sh' B0" \
      "bash '$REPO_ROOT/scripts/03_run_ablation.sh' B1" \
      "bash '$REPO_ROOT/scripts/03_run_ablation.sh' M1" \
      "bash '$REPO_ROOT/scripts/03_run_ablation.sh' M2a"
    ;;
  wave2)
    run_parallel_4gpu "wave2_ablation_loco" \
      "bash '$REPO_ROOT/scripts/03_run_ablation.sh' M2b" \
      "bash '$REPO_ROOT/scripts/03_run_ablation.sh' M3" \
      "bash '$REPO_ROOT/scripts/06_run_loco_ood.sh' B1" \
      "bash '$REPO_ROOT/scripts/06_run_loco_ood.sh' M3"
    ;;
  wave3)
    run_parallel_4gpu "wave3_resencl_and_blob" \
      "bash '$REPO_ROOT/scripts/03_run_ablation.sh' M5_ResEncL_add" \
      "bash '$REPO_ROOT/scripts/03_run_ablation.sh' M5_ResEncL_raw" \
      "bash '$REPO_ROOT/scripts/03_run_ablation.sh' B2_ResEncL" \
      "bash '$REPO_ROOT/scripts/03_run_ablation.sh' M3_add"
    ;;
  wave3_light)
    run_parallel_4gpu "wave3_light_and_resencl" \
      "bash '$REPO_ROOT/scripts/03_run_ablation.sh' M5_ResEncL_add" \
      "bash '$REPO_ROOT/scripts/03_run_ablation.sh' B2_ResEncL" \
      "bash '$REPO_ROOT/scripts/03_run_ablation.sh' M3_light" \
      "bash '$REPO_ROOT/scripts/03_run_ablation.sh' M3_raw"
    ;;
  wave4a)
    run_parallel_4gpu "wave4a_convex_resencl" \
      "bash '$REPO_ROOT/scripts/03_run_ablation.sh' M5_ResEncL_b05" \
      "bash '$REPO_ROOT/scripts/03_run_ablation.sh' M5_ResEncL_raw_b025" \
      "bash '$REPO_ROOT/scripts/03_run_ablation.sh' M5_ResEncL_raw_b05" \
      "bash '$REPO_ROOT/scripts/03_run_ablation.sh' M3_light && bash '$REPO_ROOT/scripts/03_run_ablation.sh' M3_raw && bash '$REPO_ROOT/scripts/03_run_ablation.sh' M3_raw_b05"
    ;;
  cv5_train_only)
    # Train remaining 4 folds (1, 2, 3, 4; also 0 if missing) in parallel across 4 GPUs
    # WITHOUT blocking the GPUs on CPU-only calibration (prevents Merlin idle-GPU timeout!).
    if (( $# == 0 )); then
      echo "Usage: $0 cv5_train_only <EXP_KEY> [EXP_KEY_2 ...]" >&2
      exit 1
    fi
    for exp_key in "$@"; do
      run_parallel_4gpu "cv5_${exp_key}" \
        "FOLDS='0 1' bash '$REPO_ROOT/scripts/04_run_5fold.sh' '$exp_key'" \
        "FOLDS='2' bash '$REPO_ROOT/scripts/04_run_5fold.sh' '$exp_key'" \
        "FOLDS='3' bash '$REPO_ROOT/scripts/04_run_5fold.sh' '$exp_key'" \
        "FOLDS='4' bash '$REPO_ROOT/scripts/04_run_5fold.sh' '$exp_key'"
    done
    ;;
  cv5)
    # Train remaining 4 folds (1, 2, 3, 4; also 0 if missing) in parallel across 4 GPUs,
    # then run full 80-case pooled OOF evaluation + Nested 5-Fold CV v2 & v3 calibration!
    # Usage: bash scripts/run_4gpu_stage.sh cv5 <EXP_KEY> [EXP_KEY_2 ...]
    if (( $# == 0 )); then
      echo "Usage: $0 cv5 <EXP_KEY> [EXP_KEY_2 ...]" >&2
      exit 1
    fi
    for exp_key in "$@"; do
      run_parallel_4gpu "cv5_${exp_key}" \
        "FOLDS='0 1' bash '$REPO_ROOT/scripts/04_run_5fold.sh' '$exp_key'" \
        "FOLDS='2' bash '$REPO_ROOT/scripts/04_run_5fold.sh' '$exp_key'" \
        "FOLDS='3' bash '$REPO_ROOT/scripts/04_run_5fold.sh' '$exp_key'" \
        "FOLDS='4' bash '$REPO_ROOT/scripts/04_run_5fold.sh' '$exp_key'"
      WORKERS=16 bash "$REPO_ROOT/scripts/05_eval_and_calibrate.sh" "$exp_key"
    done
    python "$REPO_ROOT/scripts/summarize_results.py" --work-dir "$TRIALS_WORK_DIR" || true
    ;;
  ablation_all)
    verify_env_and_trainers
    run_prep
    smoke_test_trainers
    run_parallel_4gpu "wave1_ablation" \
      "bash '$REPO_ROOT/scripts/03_run_ablation.sh' B0" \
      "bash '$REPO_ROOT/scripts/03_run_ablation.sh' B1" \
      "bash '$REPO_ROOT/scripts/03_run_ablation.sh' M1" \
      "bash '$REPO_ROOT/scripts/03_run_ablation.sh' M2a" || echo "[WARN] wave1 had partial failure; continuing to wave2!"
    run_parallel_4gpu "wave2_ablation_loco" \
      "bash '$REPO_ROOT/scripts/03_run_ablation.sh' M2b" \
      "bash '$REPO_ROOT/scripts/03_run_ablation.sh' M3" \
      "bash '$REPO_ROOT/scripts/06_run_loco_ood.sh' B1" \
      "bash '$REPO_ROOT/scripts/06_run_loco_ood.sh' M3" || echo "[WARN] wave2 had partial failure!"
    echo "========== [FINAL SUMMARY] =========="
    python "$REPO_ROOT/scripts/summarize_results.py" --work-dir "$TRIALS_WORK_DIR"
    ;;
  summarize)
    python "$REPO_ROOT/scripts/summarize_results.py" --work-dir "$TRIALS_WORK_DIR"
    ;;
  eval_completed)
    bash "$REPO_ROOT/scripts/eval_completed.sh"
    ;;
  prep_resencl)
    ncpu="$(nproc)"
    np_r=$(( ncpu > 16 ? 16 : ncpu ))
    np_m=$(( ncpu > 12 ? 12 : ncpu ))
    if [[ ! -f "$nnUNet_preprocessed/Dataset501_TriALS_Venous/.done_nnUNetResEncUNetLPlans" ]]; then
      nnUNetv2_plan_and_preprocess -d 501 -c 3d_fullres -np "$np_r" -pl nnUNetPlannerResEncL
      touch "$nnUNet_preprocessed/Dataset501_TriALS_Venous/.done_nnUNetResEncUNetLPlans"
    fi
    if [[ ! -f "$nnUNet_preprocessed/Dataset502_TriALS_Venous_MW/.done_nnUNetResEncUNetLPlans" ]]; then
      nnUNetv2_plan_and_preprocess -d 502 -c 3d_fullres -np "$np_m" -pl nnUNetPlannerResEncL
      touch "$nnUNet_preprocessed/Dataset502_TriALS_Venous_MW/.done_nnUNetResEncUNetLPlans"
    fi
    cp -f "$REPO_ROOT/artifacts/splits_5fold.json" "$nnUNet_preprocessed/Dataset501_TriALS_Venous/splits_final.json"
    cp -f "$REPO_ROOT/artifacts/splits_5fold.json" "$nnUNet_preprocessed/Dataset502_TriALS_Venous_MW/splits_final.json"
    ;;
  custom)
    run_parallel_4gpu "custom" "$@"
    ;;
  *)
    echo "Unknown stage: $STAGE" >&2
    exit 2
    ;;
esac
