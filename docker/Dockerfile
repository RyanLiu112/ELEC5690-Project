# ==============================================================================
# ELEC5690 Final Project — Group02 (`finalproj-group02`)
# 100% Pure From-Scratch, Portal-Venous-Only 3D Liver Lesion Segmentation
# ==============================================================================
#
# Recommended one-command build & export (downloads + verifies weights from HF):
#   bash docker/build_for_submission.sh
#
# Manual build from repository root (after unpacking weights into docker/src/nnUNet_results/):
#   docker build --platform linux/amd64 -t finalproj-group02 .
#   docker save finalproj-group02 | gzip -1 > finalproj-group02.tar.gz
#
# CUDA Base Image Compatibility (`--build-arg BASE_IMAGE=...`):
#   - Default (Driver >= 525.60 — V100/T4/RTX 3090/4090/A100/A6000/L40/H100):
#       pytorch/pytorch:2.5.1-cuda12.1-cudnn9-runtime
#   - Newer Driver >= 550.54:
#       pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime
#   - Blackwell Driver >= 570.26 (RTX 5090 / RTX PRO 6000 sm_120):
#       pytorch/pytorch:2.8.0-cuda12.8-cudnn9-runtime
#
# Official TriALS Runtime Contract (100% offline, `--network none`):
#   docker run --rm --gpus all --network none -v <data_dir>:/data finalproj-group02 \
#       /data/test.csv /data/inputs /data/predictions
# ==============================================================================

ARG BASE_IMAGE=pytorch/pytorch:2.5.1-cuda12.1-cudnn9-runtime
FROM ${BASE_IMAGE}

LABEL org.opencontainers.image.title="finalproj-group02" \
      org.opencontainers.image.description="HKUST ELEC5690 Fall 2026 Group02 — Pure From-Scratch 3D Liver Lesion Segmentation (TriALS Task 1)" \
      org.opencontainers.image.authors="Runze Liu, Yuxiao Ye"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    DEBIAN_FRONTEND=noninteractive \
    PYTHONPATH=/user:/user/pkg \
    nnUNet_raw=/tmp/nnunet_raw \
    nnUNet_preprocessed=/tmp/nnunet_preprocessed \
    nnUNet_results=/user/nnUNet_results \
    nnUNet_extTrainer=/user/pkg/trials_g02/nnunet_ext/trainers \
    MPLCONFIGDIR=/tmp/matplotlib \
    XDG_CACHE_HOME=/tmp/.cache \
    OMP_NUM_THREADS=4 \
    MKL_NUM_THREADS=4

WORKDIR /user

# Minimal system runtime library for OpenMP / SimpleITK / scipy
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Install deterministic inference dependencies while pinning base image's CUDA PyTorch
COPY docker/requirements.txt /user/requirements.txt
RUN set -eux; \
    python -c "import torch; assert torch.version.cuda is not None, 'Base image missing CUDA PyTorch'; print('torch==' + torch.__version__.split('+')[0])" > /tmp/torch_constraint.txt; \
    python -m pip install --no-cache-dir --default-timeout=120 --retries=5 \
      -c /tmp/torch_constraint.txt \
      -r /user/requirements.txt; \
    rm -f /tmp/torch_constraint.txt; \
    python -c "import torch, nnunetv2, SimpleITK, nibabel, scipy, numpy; assert torch.version.cuda is not None, 'CUDA PyTorch was overwritten!'; print('Stack verified:', torch.__version__, 'CUDA:', torch.version.cuda, 'scipy:', scipy.__version__)"

# Copy Group02 shared package (`trials_g02`: multi-window CT, hysteresis v3, custom trainers)
COPY src/trials_g02 /user/pkg/trials_g02

# Register custom `nnUNetTrainer_TriALS_*` classes directly inside nnunetv2 package
RUN python -c "\
from pathlib import Path; import shutil, nnunetv2; \
dst = Path(nnunetv2.__path__[0]) / 'training' / 'nnUNetTrainer' / 'variants' / 'trials_g02'; \
dst.mkdir(parents=True, exist_ok=True); \
(dst / '__init__.py').touch(); \
shutil.copy2('/user/pkg/trials_g02/nnunet_ext/trainers/nnUNetTrainer_TriALS.py', dst / 'nnUNetTrainer_TriALS.py')"

# Copy Docker inference entrypoint + bundled pure from-scratch weights (`docker/src/nnUNet_results/`)
COPY docker/src /user
RUN chmod a+rx /user/run.sh && chmod -R a+rX /user

# Build-time self-check: verifies compliance, trainer discovery, all 15 fold checkpoints,
# and live nnUNetPredictor deserialization (pass `--build-arg SKIP_WEIGHT_CHECK=1` for dry-run CI only)
ARG SKIP_WEIGHT_CHECK=0
RUN SKIP_WEIGHT_CHECK=${SKIP_WEIGHT_CHECK} python /user/verify_bundle.py

# Official TriALS entrypoint contract: receives <test.csv> <input_dir> <output_dir>
ENTRYPOINT [ "/bin/bash", "/user/run.sh" ]
