# ELEC5690 Final Project — TriALS Task 1 (Group02)

**Metric-Aligned & Domain-Robust 3D Liver Lesion Segmentation on Portal Venous-Phase CT**  
**Team**: Group02 — LIU, Runze & YE, Yuxiao (HKUST ELEC5690, Fall 2026)  
**Compliance**: **100% Pure From-Scratch, 100% Portal-Venous-Phase CT Only** (strictly zero external datasets and zero publicly available pretrained medical weights)  
**GitHub Repo**: `https://github.com/RyanLiu112/ELEC5690-Project.git`  
**Checkpoints (HuggingFace)**: [`RyanLiu112/ELEC5690-Group02-TriALS-Checkpoints`](https://huggingface.co/RyanLiu112/ELEC5690-Group02-TriALS-Checkpoints)  
**Deliverables (Due 2026-12-14 18:00 HKT)**: CVPR 2027 PDF Report (`report/main.pdf`, 8 pages) · `finalproj-group02.tar.gz` Offline Docker Archive · 5-Min Presentation Slides (`presentation/ELEC5690_Group02_Final_Presentation.pptx`)

---

## 1. Final Pure From-Scratch Results (All 80 Cases, Unmodified Official `evaluate.py`)

All 5-fold OOF and LOCO OOD metrics below are logged in [`artifacts/experiment_log.csv`](artifacts/experiment_log.csv) (197 verified pure from-scratch runs):

| System (100% Pure From-Scratch, Venous-Only) | Dice/c ↑ | LesDice ↑ | Prec>.5 ↑ | Prec>0 ↑ | Rec>.5 ↑ | Rec>0 ↑ | **Mean6 ↑** | Empty (6) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `B1` (`ResEnc-M` raw HU baseline, 250ep) | 0.5060 | 0.7888 | 0.5625 | 0.7222 | 0.4227 | 0.5427 | 0.5908 | 0/6 |
| `M3` (`ResEnc-M` Multi-Window + OOD + InvSqrt + Blob, 250ep, Hyst v3) | 0.5548 | 0.7931 | 0.5538 | 0.7204 | 0.3910 | 0.5086 | 0.5862 | 2/6 |
| `M5L_mw_500ep` (`ResEnc-L` Multi-Window + Blob, 500ep, Hyst v3) | 0.6118 | 0.8087 | 0.5469 | 0.7135 | 0.4530 | 0.5912 | 0.6185 | 5/6 |
| `M5L_raw_500ep` (`ResEnc-L` Raw HU + InvSqrt + Blob, 500ep, Hyst v3) | 0.6006 | 0.8165 | 0.6250 | 0.7794 | 0.4496 | 0.5607 | 0.6423 | 5/6 |
| **`C1_LowRes + M5L_mw + M5L_raw + M3`** (4-model Multi-FOV, Hyst v3) | 0.6305 | 0.8127 | **0.6640** | **0.8320** | 0.4153 | 0.5205 | 0.6475 | **6/6** |
| **Champion (`M5L_mw_500ep + M5L_raw_500ep + M3`, `arith` + Hyst v3)** | **0.6408** | **0.8143** | 0.6069 | 0.7724 | **0.4809** | **0.6120** | **0.6546** | 5/6 |

- **Statistical Significance (`Champion` vs `B1` raw baseline, $N=80$)**: $+0.1348$ Dice/c (**Wilcoxon $p = 2.8 \times 10^{-5}$**, 55 wins / 5 ties / 20 losses), $+0.0638$ Mean6.
- **Cross-Center LOCO OOD Stress Test (Egypt 60 → Unseen China 20)**: Raw baseline `B1` collapses to `Dice/c = 0.0253` (`Rec>0 = 0.0952`), whereas our Multi-Window + Physics OOD + Instance-Aware model reaches **`Dice/c = 0.6499`** (**$25.7\times$ Dice/c gain**, `Rec>0 = 0.8095`) on completely unseen China scanners.

---

## 2. Turnkey Offline Docker Build (`finalproj-group02.tar.gz`)

Pure-inference checkpoints (optimizer buffers stripped, SHA256-verified) are publicly hosted on HuggingFace:  
[`https://huggingface.co/RyanLiu112/ELEC5690-Group02-TriALS-Checkpoints`](https://huggingface.co/RyanLiu112/ELEC5690-Group02-TriALS-Checkpoints)

### One-Command Build, Verification & Export (Recommended)
```bash
git clone https://github.com/RyanLiu112/ELEC5690-Project.git
cd ELEC5690-Project

# Downloads 3 champion 5-fold archives -> verifies SHA256 -> unpacks -> builds linux/amd64
# -> runs offline (--network none) verify_bundle.py -> exports & reload-tests finalproj-group02.tar.gz
bash docker/build_for_submission.sh

# Optional: run a 3-case offline (--network none) smoke test against TriALS scans
bash docker/build_for_submission.sh --smoke-data /path/to/Dataset_TriALS
```

> Full step-by-step instructions, `hf-mirror.com` tip, CUDA driver `BASE_IMAGE` table, and submission checklist: **[`docker/DOCKER_BUILD_GUIDE.md`](docker/DOCKER_BUILD_GUIDE.md)**.

### Manual Docker Build from Repository Root
After unpacking `01_M5L_mw_500ep_5fold.tar.gz`, `02_M5L_raw_500ep_5fold.tar.gz`, and `03_M3_mw_250ep_5fold.tar.gz` into `docker/src/nnUNet_results/`:

```bash
docker build --platform linux/amd64 -t finalproj-group02 .
docker save finalproj-group02 | gzip -1 > finalproj-group02.tar.gz
```

---

## 3. Core Three-Pillar Method (100% Venous-Only, Zero External Data)

1. **Multi-Window Radiologist CT Representation + Physics OOD Augmentation** (`src/trials_g02/data/windowing.py`, `nnunet_ext/ood_augment.py`): 3 physical HU channels (`[-20,180]`, `[-160,240]`, `[-300,500]` HU → `[0, 1]`, `noNorm` for zero fold leakage & immunity to `-3024/-2048/+13117` outliers) paired with synchronized bolus contrast, scanner noise, and axial Z-blur augmentations — plus cross-representation fusion with Raw HU `CTNormalization`.
2. **Dust-Filtered Volume-Weighted Instance Sampling + ROI-Scoped Blob Loss** (`nnunet_ext/instance_sampler.py`, `nnunet_ext/blob_loss.py`): Filters `<10 mm³` annotation dust, samples patches by 3D lesion instance weighted by $w_i = \mathrm{clip}(\sqrt{V_{\text{median}}/V_i}, 1/3, 3)$, and trains with local-shell instance Blob Loss + global Dice+CE.
3. **Nested-CV 3D Hysteresis v3 (Seed-and-Grow) + Physical-Prior Post-Processing** (`postprocess/hysteresis.py`, `postprocess/calibrate.py`): Decouples confident lesion detection ($\tau_{\text{seed}}=0.60$) from complete boundary recovery ($\tau_{\text{grow}}=0.15$) with morphological closing (`close_iters=1`), physical volume floor (`80 mm³`), and relative volume ratio filtering (`0.003`), calibrated strictly inside nested 5-fold CV.

---

## 4. Repository Structure

```text
ELEC5690-Project/
├── Dockerfile               # Offline submission Dockerfile (synced identically with docker/Dockerfile)
├── .dockerignore            # Keeps build context lean (excludes weights_hf/, report/, .git, *.tar.gz)
├── requirements.txt         # Full pure from-scratch training, eval & packaging dependencies
├── pyproject.toml           # Editable package metadata (`trials_g02`)
├── artifacts/               # Frozen 80-case audit CSVs, 5-fold & LOCO splits, 197-run experiment_log.csv
├── configs/                 # Declarative experiment ladder (experiments.json)
├── docs/                    # RESEARCH_SURVEY.md, PROJECT_PLAN.md, COLLABORATION.md
├── vendor/trials_eval/      # UNMODIFIED official xmed-lab/TriALS evaluate.py + helpers/
├── src/trials_g02/
│   ├── data/                # audit.py, splits.py, windowing.py, prepare_nnunet.py
│   ├── nnunet_ext/          # blob_loss.py, instance_sampler.py, ood_augment.py, dataloader.py, trainers/
│   ├── postprocess/         # hysteresis.py, calibrate.py (Nested 5-Fold CV)
│   ├── eval/                # official_eval.py (strict preflight), diagnostics.py (size bins + bootstrap)
│   └── viz/                 # visualize.py (CVPR overlays & ablation charts)
├── scripts/                 # 01_audit_and_split.sh ... 07_build_and_test_docker.sh & eval helpers
├── docker/
│   ├── Dockerfile           # Identical mirror of root Dockerfile
│   ├── requirements.txt     # Lean deterministic Docker inference dependencies
│   ├── build_for_submission.sh  # One-command HF download + SHA256 + build + export + verify script
│   ├── DOCKER_BUILD_GUIDE.md    # Bilingual step-by-step Docker build guide
│   └── src/                 # main.py, Model.py, run.sh, inference_config.json, verify_bundle.py
├── report/                  # CVPR 2027 8-page report (main.tex, main.pdf, fig/fig1..fig6)
├── presentation/            # 12-slide HKUST Beamer PDF, editable PPTX (w/ notes), speaking script
└── tests/                   # Fast unit & Docker contract tests (`unittest` / `pytest`)
```

---

## 5. Training & Evaluation Environment Setup

```bash
# 1. Install CUDA-enabled PyTorch first (choose wheel matching your NVIDIA driver; avoid torch 2.9.*)
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121

# 2. Install pure from-scratch dependencies & package
pip install -r requirements.txt
pip install -e .

# 3. Verify unit & Docker contract tests pass (<2s)
PYTHONPATH=src python -m unittest discover -s tests -v
```
