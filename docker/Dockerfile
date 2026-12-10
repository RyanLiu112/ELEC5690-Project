# ELEC5690 Final Project — Group02 (`finalproj-group02`)
# Base OS: Ubuntu 22.04 LTS + Python 3.11 + PyTorch 2.8.0
# Note on CUDA tag for final TA submission:
#   - Host driver >= 570 (or Blackwell): pytorch/pytorch:2.8.0-cuda12.8-cudnn9-runtime
#   - Host driver 550-569 (3090/4090/A100): swap base to pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime
#   - Host driver 525-549: swap base to pytorch/pytorch:2.5.1-cuda12.1-cudnn9-runtime
# Build from repository root:
#   docker build --platform linux/amd64 -f docker/Dockerfile -t finalproj-group02 .
# Export archive:
#   docker save finalproj-group02 | gzip -1 > finalproj-group02.tar.gz

FROM pytorch/pytorch:2.8.0-cuda12.8-cudnn9-runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/user:/user/pkg \
    nnUNet_extTrainer=/user/pkg/trials_g02/nnunet_ext/trainers \
    TOTALSEG_WEIGHTS_PATH=/user/totalseg_weights \
    TOTALSEG_HOME_DIR=/user/totalseg_weights \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    OMP_NUM_THREADS=4

WORKDIR /user

# Minimal system libs for SimpleITK / nibabel
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Install minimal inference dependencies (no mamba-ssm compilation bloat)
COPY docker/requirements.txt /user/requirements.txt
RUN python -m pip install --no-cache-dir -r /user/requirements.txt

# Copy our shared library (`trials_g02`: windowing, hysteresis, custom trainers)
COPY src/trials_g02 /user/pkg/trials_g02

# Register custom trainers inside nnunetv2 package directly (ensures discovery across all nnunetv2 versions)
RUN python -c "from pathlib import Path; import nnunetv2, shutil; dst=Path(nnunetv2.__path__[0])/'training'/'nnUNetTrainer'/'variants'/'trials_g02'; dst.mkdir(parents=True, exist_ok=True); (dst/'__init__.py').touch(); shutil.copy2('/user/pkg/trials_g02/nnunet_ext/trainers/nnUNetTrainer_TriALS.py', dst/'nnUNetTrainer_TriALS.py')"

# Copy Docker inference entrypoint + bundled weights (place final weights in docker/src/nnUNet_results/)
COPY docker/src /user
RUN chmod +x /user/run.sh

# Official TriALS entrypoint contract: receives <test.csv> <input_dir> <output_dir>
ENTRYPOINT [ "/bin/bash", "/user/run.sh" ]
