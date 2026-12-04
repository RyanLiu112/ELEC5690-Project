#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"

echo "[Stage 1] Auditing read-only TriALS dataset at: $TRIALS_DATA_DIR"
python -m trials_g02.data.audit \
  --data-dir "$TRIALS_DATA_DIR" \
  --out-dir "$REPO_ROOT/artifacts" \
  --workers 8

echo "[Stage 1] Freezing Stratified 5-Fold CV & Egypt->China LOCO splits"
python -m trials_g02.data.splits \
  --manifest "$REPO_ROOT/artifacts/dataset_manifest.csv" \
  --out-dir "$REPO_ROOT/artifacts" \
  --seed 42
