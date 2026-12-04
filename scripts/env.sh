#!/usr/bin/env bash
# Shared environment variables for ELEC5690 Group02 (source this file before running scripts).
# Server default paths:
#   Repo : /mnt/bn/videocut-dreamina/lrz/ELEC5690-Project
#   Data : /mnt/bn/videocut-dreamina/lrz/hf_models/TriALS  (auto-resolves Dataset_TriALS/ if present)
# Override TRIALS_DATA_DIR or TRIALS_WORK_DIR in your shell when running on another machine.

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export REPO_ROOT

# Read-only source TriALS dataset (NEVER write here!)
_RAW_DATA_DIR="${TRIALS_DATA_DIR:-/mnt/bn/videocut-dreamina/lrz/hf_models/TriALS}"
if [[ -d "$_RAW_DATA_DIR/Dataset_TriALS/imagesTr" ]]; then
  export TRIALS_DATA_DIR="$_RAW_DATA_DIR/Dataset_TriALS"
else
  export TRIALS_DATA_DIR="$_RAW_DATA_DIR"
fi

# Writable workspace for nnU-Net raw/preprocessed/results & experiment outputs
# Defaults to /mnt/bn/videocut-dreamina/lrz/ELEC5690-Project/work on server
export TRIALS_WORK_DIR="${TRIALS_WORK_DIR:-$REPO_ROOT/work}"

export nnUNet_raw="$TRIALS_WORK_DIR/nnUNet_raw"
export nnUNet_preprocessed="$TRIALS_WORK_DIR/nnUNet_preprocessed"
export nnUNet_results="$TRIALS_WORK_DIR/nnUNet_results"
export nnUNet_extTrainer="$REPO_ROOT/src/trials_g02/nnunet_ext/trainers"
export PYTHONPATH="$REPO_ROOT/src:${PYTHONPATH:-}"

mkdir -p "$nnUNet_raw" "$nnUNet_preprocessed" "$nnUNet_results"
