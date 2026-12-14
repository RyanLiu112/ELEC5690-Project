#!/usr/bin/env bash
set -euo pipefail
WORK="/m2v_intern_v3/yeyuxiao/verl-omni-1130h3/codex/1212在润泽ckpt基础上继续构建"
REPO="$WORK/ELEC5690-Project"
V2="/m2v_intern_v3/yeyuxiao/verl-omni-1130h3/codex/1210悉尼做xiaomeng项目/v2"
DATA_ROOT="/m2v_intern_v3/yeyuxiao/verl-omni-1130h3/codex/1210悉尼做xiaomeng项目/data/TriALS-Seg/Dataset_TriALS"
OOF="$WORK/oof_probs_teammate"

echo "[AutoTrigger] Waiting for 01_std, 02_std, 03_std to all reach 80/80..."
while true; do
  n1=$(find "$OOF/01_M5L_mw_500_std" -maxdepth 1 -name '*.npz' 2>/dev/null | wc -l || true)
  n2=$(find "$OOF/02_M5L_raw_500_std" -maxdepth 1 -name '*.npz' 2>/dev/null | wc -l || true)
  n3=$(find "$OOF/03_M3_mw_250_std" -maxdepth 1 -name '*.npz' 2>/dev/null | wc -l || true)
  if [ "$n1" -ge 80 ] && [ "$n2" -ge 80 ] && [ "$n3" -ge 80 ]; then
    echo "[AutoTrigger] ALL 3 CHAMPION OOF SETS READY (80/80 each)! Launching Training-Free Championship Suite..."
    break
  fi
  sleep 20
done

OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /tmp/trials_g02_venv/bin/python -u \
  "$REPO/scripts/run_full_training_free_champion.py" \
  --oof-root "$OOF" \
  --gt-dir "$V2/splits/references" \
  --ct-dir "$DATA_ROOT/imagesTr" \
  --priors-root "$V2/anatomy_priors" \
  --zs-atlas-dir "$V2/oof_probs/zeroshot_atlasnet_raw" \
  --out-root "$WORK/tf_champion_80" \
  --workers 16 \
  2>&1 | tee "$WORK/logs_infer/tf_champion_80.log"
