#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"

# Stage 7: Build, export, reload, and end-to-end verify `finalproj-group02` Docker image.
# For standalone/teammate builds that also pull checkpoints from HuggingFace automatically,
# prefer `bash docker/build_for_submission.sh`.

IMAGE_NAME="finalproj-group02"
BASE_IMAGE="${BASE_IMAGE:-pytorch/pytorch:2.5.1-cuda12.1-cudnn9-runtime}"
ARCHIVE_PATH="$TRIALS_WORK_DIR/${IMAGE_NAME}.tar.gz"
SAMPLE_DIR="$TRIALS_WORK_DIR/docker_smoke_data"

cd "$REPO_ROOT"

if [[ ! -d "$REPO_ROOT/docker/src/nnUNet_results" ]]; then
  echo "ERROR: Place trained model folders under docker/src/nnUNet_results/ before building," >&2
  echo "       or run: bash docker/build_for_submission.sh" >&2
  exit 1
fi

echo "[Docker 1/5] Building linux/amd64 image: $IMAGE_NAME (base=$BASE_IMAGE)"
docker build --platform linux/amd64 --build-arg "BASE_IMAGE=${BASE_IMAGE}" -f Dockerfile -t "$IMAGE_NAME" .

echo "[Docker 2/5] Exporting compressed archive: $ARCHIVE_PATH"
docker save "$IMAGE_NAME" | gzip -1 > "$ARCHIVE_PATH"
ls -lh "$ARCHIVE_PATH"

echo "[Docker 3/5] Reloading image from .tar.gz archive & running offline self-check..."
docker rmi "$IMAGE_NAME" || true
docker load -i "$ARCHIVE_PATH"
docker run --rm --platform linux/amd64 --network none --entrypoint python "$IMAGE_NAME" /user/verify_bundle.py

echo "[Docker 4/5] Preparing multi-case local smoke test (1 Egypt small, 1 China large, 1 Empty venous)..."
rm -rf "$SAMPLE_DIR"
mkdir -p "$SAMPLE_DIR/inputs" "$SAMPLE_DIR/ground_truth" "$SAMPLE_DIR/predictions"
printf "TriALS-12\nTriALS-202\nTriALS-29\n" > "$SAMPLE_DIR/test.csv"
for cid in TriALS-12 TriALS-202 TriALS-29; do
  cp "$TRIALS_DATA_DIR/imagesTr/$cid/${cid}_venous.nii.gz" "$SAMPLE_DIR/inputs/${cid}_0000.nii.gz"
  cp "$TRIALS_DATA_DIR/labelsTr/$cid/${cid}_venous.nii.gz" "$SAMPLE_DIR/ground_truth/${cid}.nii.gz"
done

echo "[Docker 5/5] Running offline (--network none) container & evaluating with official TriALS evaluate.py..."
GPU_FLAGS=""
if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi >/dev/null 2>&1; then
  GPU_FLAGS="--gpus all"
fi
# shellcheck disable=SC2086
docker run --rm --platform linux/amd64 --network none $GPU_FLAGS \
  -v "$SAMPLE_DIR:/data" \
  "$IMAGE_NAME" \
  /data/test.csv /data/inputs /data/predictions

python -m trials_g02.eval.official_eval \
  --ids-csv "$SAMPLE_DIR/test.csv" \
  --pred-dir "$SAMPLE_DIR/predictions" \
  --gt-dir "$SAMPLE_DIR/ground_truth" \
  --metrics-dir "$SAMPLE_DIR/metrics"

echo "[Docker] End-to-end offline verification PASSED! Ready to upload $ARCHIVE_PATH"
