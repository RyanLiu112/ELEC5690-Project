#!/usr/bin/env bash
# ==============================================================================
# Turnkey Submission Builder for ELEC5690 Group02 (`finalproj-group02`)
# ==============================================================================
# Downloads our 100% pure from-scratch 5-fold checkpoints from HuggingFace,
# verifies SHA256 integrity, extracts them into `docker/src/nnUNet_results/`,
# builds the offline `linux/amd64` Docker image, exports `finalproj-group02.tar.gz`,
# reloads and verifies the exported archive, and optionally runs a 3-case
# offline (`--network none`) inference smoke test.
#
# Quickstart:
#   bash docker/build_for_submission.sh
#
# Tip for mainland China / slow HF networks:
#   HF_ENDPOINT=https://hf-mirror.com bash docker/build_for_submission.sh
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

HF_REPO="RyanLiu112/ELEC5690-Group02-TriALS-Checkpoints"
HF_ENDPOINT="${HF_ENDPOINT:-https://huggingface.co}"
IMAGE_NAME="finalproj-group02"
BASE_IMAGE="${BASE_IMAGE:-pytorch/pytorch:2.5.1-cuda12.1-cudnn9-runtime}"
WEIGHTS_DIR="${REPO_ROOT}/weights_hf"
OUTPUT_ARCHIVE="${REPO_ROOT}/${IMAGE_NAME}.tar.gz"
SMOKE_DATA_DIR=""
SKIP_EXPORT=0
INCLUDE_C1=0

usage() {
  cat <<'EOF'
Usage: bash docker/build_for_submission.sh [OPTIONS]

Options:
  --base-image <image>   Override PyTorch CUDA base image
                         (default: pytorch/pytorch:2.5.1-cuda12.1-cudnn9-runtime)
  --weights-dir <dir>    Directory to cache downloaded HF archives (default: ./weights_hf)
  --output <path>        Output .tar.gz path (default: ./finalproj-group02.tar.gz)
  --smoke-data <dir>     Optional path to TriALS Dataset_TriALS dir (containing imagesTr/)
                         to run a 3-case offline (--network none) Docker inference test
  --include-c1-lowres    Also download & unpack optional 4th model (04_C1_LowRes_raw_250ep_5fold.tar.gz)
  --skip-export          Build & verify image without exporting .tar.gz archive
  -h, --help             Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --base-image) BASE_IMAGE="$2"; shift 2 ;;
    --weights-dir) WEIGHTS_DIR="$2"; shift 2 ;;
    --output) OUTPUT_ARCHIVE="$2"; shift 2 ;;
    --smoke-data) SMOKE_DATA_DIR="$2"; shift 2 ;;
    --include-c1-lowres) INCLUDE_C1=1; shift ;;
    --skip-export) SKIP_EXPORT=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "ERROR: Unknown option: $1" >&2; usage; exit 1 ;;
  esac
done

ARCHIVES=(
  "01_M5L_mw_500ep_5fold.tar.gz"
  "02_M5L_raw_500ep_5fold.tar.gz"
  "03_M3_mw_250ep_5fold.tar.gz"
)
if [[ "$INCLUDE_C1" -eq 1 ]]; then
  ARCHIVES+=("04_C1_LowRes_raw_250ep_5fold.tar.gz")
fi

# Cross-platform SHA256 helper (Linux sha256sum / macOS shasum)
calc_sha256() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$1" | awk '{print $1}'
  elif command -v shasum >/dev/null 2>&1; then
    shasum -a 256 "$1" | awk '{print $1}'
  else
    echo "ERROR: Neither sha256sum nor shasum found." >&2
    exit 1
  fi
}

download_file() {
  local fname="$1"
  local resume="${2:-0}"
  local dst="${WEIGHTS_DIR}/${fname}"
  local url="${HF_ENDPOINT%/}/${HF_REPO}/resolve/main/${fname}"
  echo "  -> Downloading ${fname} from ${HF_ENDPOINT} ..."
  if command -v curl >/dev/null 2>&1; then
    if [[ "$resume" -eq 1 ]]; then
      curl -fL --retry 5 --retry-delay 5 -C - -o "$dst" "$url"
    else
      curl -fL --retry 5 --retry-delay 5 -o "$dst" "$url"
    fi
  elif command -v wget >/dev/null 2>&1; then
    if [[ "$resume" -eq 1 ]]; then
      wget -c --tries=5 -O "$dst" "$url"
    else
      wget --tries=5 -O "$dst" "$url"
    fi
  else
    echo "ERROR: Neither curl nor wget found. Please install curl." >&2
    exit 1
  fi
}

verify_archive_sha256() {
  local fname="$1"
  local fpath="${WEIGHTS_DIR}/${fname}"
  local expected
  expected="$(tr -d '\r' < "${WEIGHTS_DIR}/SHA256SUMS.txt" | awk -v f="$fname" '$2 == f {print $1}')"
  if [[ -z "$expected" ]]; then
    echo "ERROR: ${fname} not listed in SHA256SUMS.txt" >&2
    exit 1
  fi
  if [[ ! -f "$fpath" ]]; then
    return 1
  fi
  local actual
  actual="$(calc_sha256 "$fpath")"
  if [[ "$actual" == "$expected" ]]; then
    echo "  [OK] SHA256 verified: ${fname} (${actual:0:12}...)"
    return 0
  else
    echo "  [MISMATCH] ${fname}: got ${actual}, expected ${expected}" >&2
    return 1
  fi
}

if ! command -v docker >/dev/null 2>&1; then
  echo "ERROR: 'docker' CLI not found. Please install Docker Desktop or Docker Engine first." >&2
  exit 1
fi
if ! docker info >/dev/null 2>&1; then
  echo "ERROR: Docker daemon is not running. Start Docker and retry." >&2
  exit 1
fi

cd "$REPO_ROOT"
mkdir -p "$WEIGHTS_DIR" "${REPO_ROOT}/docker/src/nnUNet_results"

echo "=================================================================="
echo "ELEC5690 Group02 — Turnkey Docker Build (${IMAGE_NAME})"
echo "  HF Repo    : ${HF_REPO}"
echo "  Base Image : ${BASE_IMAGE}"
echo "  Weights Dir: ${WEIGHTS_DIR}"
echo "  Output Tar : ${OUTPUT_ARCHIVE}"
echo "=================================================================="

echo ""
echo "[1/5] Downloading & verifying SHA256SUMS.txt + pure from-scratch checkpoints..."
download_file "SHA256SUMS.txt" 0
for fname in "${ARCHIVES[@]}"; do
  if verify_archive_sha256 "$fname"; then
    echo "  -> Using verified cached ${fname}"
  else
    # Try resuming an incomplete download first; if still mismatched, redownload cleanly
    download_file "$fname" 1 || { rm -f "${WEIGHTS_DIR}/${fname}"; download_file "$fname" 0; }
    if ! verify_archive_sha256 "$fname"; then
      echo "  -> Retrying fresh download for ${fname}..."
      rm -f "${WEIGHTS_DIR}/${fname}"
      download_file "$fname" 0
      if ! verify_archive_sha256 "$fname"; then
        echo "ERROR: SHA256 verification failed for ${fname}." >&2
        exit 1
      fi
    fi
  fi
done

echo ""
echo "[2/5] Extracting 5-fold pure from-scratch weights into docker/src/nnUNet_results/..."
for fname in "${ARCHIVES[@]}"; do
  echo "  -> Extracting ${fname} ..."
  tar -xzf "${WEIGHTS_DIR}/${fname}" -C "${REPO_ROOT}/docker/src/nnUNet_results/"
done

CKPT_COUNT="$(find "${REPO_ROOT}/docker/src/nnUNet_results" -name "checkpoint_final.pth" | wc -l | tr -d ' ')"
EXPECTED_CKPTS="$(( ${#ARCHIVES[@]} * 5 ))"
echo "  [OK] Extracted ${CKPT_COUNT} fold checkpoints (expected >= ${EXPECTED_CKPTS})."
if [[ "$CKPT_COUNT" -lt "$EXPECTED_CKPTS" ]]; then
  echo "ERROR: Expected at least ${EXPECTED_CKPTS} checkpoints, found ${CKPT_COUNT}." >&2
  exit 1
fi

echo ""
echo "[3/5] Building linux/amd64 offline Docker image '${IMAGE_NAME}'..."
echo "      (Includes build-time compliance, trainer discovery & fold_0 deserialization check)"
docker build \
  --platform linux/amd64 \
  --build-arg "BASE_IMAGE=${BASE_IMAGE}" \
  -f "${REPO_ROOT}/Dockerfile" \
  -t "${IMAGE_NAME}" \
  "${REPO_ROOT}"

echo ""
echo "[4/5] Running offline (--network none) container self-check..."
docker run --rm --platform linux/amd64 --network none \
  --entrypoint python \
  "${IMAGE_NAME}" \
  /user/verify_bundle.py

if [[ "$SKIP_EXPORT" -eq 0 ]]; then
  echo ""
  echo "[5/5] Exporting & reload-testing '${OUTPUT_ARCHIVE}'..."
  docker save "${IMAGE_NAME}" | gzip -1 > "${OUTPUT_ARCHIVE}"
  OUT_SHA="$(calc_sha256 "${OUTPUT_ARCHIVE}")"
  ls -lh "${OUTPUT_ARCHIVE}"
  echo "  SHA256: ${OUT_SHA}"

  echo "  -> Testing 'docker load' from exported archive..."
  docker load -i "${OUTPUT_ARCHIVE}"
else
  echo ""
  echo "[5/5] Skipping .tar.gz export (--skip-export)."
fi

if [[ -n "$SMOKE_DATA_DIR" ]]; then
  echo ""
  echo "[Smoke Test] Running 3-case offline (--network none) inference check..."
  DATA_ROOT="$SMOKE_DATA_DIR"
  if [[ -d "${DATA_ROOT}/Dataset_TriALS/imagesTr" ]]; then
    DATA_ROOT="${DATA_ROOT}/Dataset_TriALS"
  fi
  if [[ ! -d "${DATA_ROOT}/imagesTr" ]]; then
    echo "ERROR: Could not find imagesTr/ under ${SMOKE_DATA_DIR}" >&2
    exit 1
  fi

  SAMPLE_DIR="${REPO_ROOT}/docker/sample_test_data"
  rm -rf "$SAMPLE_DIR"
  mkdir -p "${SAMPLE_DIR}/inputs" "${SAMPLE_DIR}/predictions"
  printf "TriALS-12\nTriALS-202\nTriALS-29\n" > "${SAMPLE_DIR}/test.csv"
  for cid in TriALS-12 TriALS-202 TriALS-29; do
    cp "${DATA_ROOT}/imagesTr/${cid}/${cid}_venous.nii.gz" "${SAMPLE_DIR}/inputs/${cid}_0000.nii.gz"
  done

  if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi >/dev/null 2>&1; then
    echo "  -> NVIDIA GPU detected; running full 5-fold + TTA GPU inference."
    docker run --rm --platform linux/amd64 --network none --gpus all \
      -v "${SAMPLE_DIR}:/data" \
      "${IMAGE_NAME}" \
      /data/test.csv /data/inputs /data/predictions
  else
    echo "  -> No NVIDIA GPU detected; running CPU fallback smoke test (fold_0, no TTA)."
    docker run --rm --platform linux/amd64 --network none \
      -v "${SAMPLE_DIR}:/data" \
      "${IMAGE_NAME}" \
      /data/test.csv /data/inputs /data/predictions
  fi

  # Verify outputs inside the container itself (zero host Python deps needed!)
  docker run --rm --platform linux/amd64 --network none \
    --entrypoint python \
    -v "${SAMPLE_DIR}:/data" \
    "${IMAGE_NAME}" \
    -c "
import nibabel as nib, numpy as np
for cid in ['TriALS-12', 'TriALS-202', 'TriALS-29']:
    img = nib.load(f'/data/inputs/{cid}_0000.nii.gz')
    seg = nib.load(f'/data/predictions/{cid}.nii.gz')
    arr = np.asarray(seg.dataobj)
    uniq = set(np.unique(arr).tolist())
    assert arr.shape == img.shape, f'{cid}: shape mismatch {arr.shape} != {img.shape}'
    assert uniq.issubset({0, 1}), f'{cid}: non-binary labels {uniq}'
    print(f'  [OK] {cid}.nii.gz shape={arr.shape} dtype={arr.dtype} uniq={sorted(uniq)} fg_vox={int((arr>0).sum())}')
print('[Smoke Test] ALL 3 CASES PASSED OFFLINE BINARY CONTRACT!')
"
fi

echo ""
echo "=================================================================="
echo "SUCCESS! Submission image '${IMAGE_NAME}' is built and verified."
if [[ "$SKIP_EXPORT" -eq 0 ]]; then
  echo "Ready to submit: ${OUTPUT_ARCHIVE}"
fi
echo "=================================================================="
