# ELEC5690 Final Project — TriALS Task 1 (Group02)

**Metric-Aligned & Domain-Robust 3D Liver Lesion Segmentation on Portal Venous-Phase CT**  
**Team**: Group02 — LIU, Runze & YE, Yuxiao (HKUST ELEC5690, Fall 2026)  
**GitHub Repo**: `https://github.com/RyanLiu112/ELEC5690-Project.git`  
**Deliverables (Due 2026-12-14 18:00)**: CVPR 2027 PDF Report (≤8 pages) · `finalproj-group02.tar.gz` Docker Archive · 5-Min Presentation Slides (Dec 15, 08:57)

---

## 1. Real 80-Case Dataset Audit Highlights (`artifacts/audit_summary.json`)

We audited all 80 public TriALS Task 1 venous-phase CT pairs (read-only) and froze exact balanced splits (`artifacts/splits_5fold.json`, every fold has **64 train / 16 val = 12 Egypt + 4 China**):

- **Cohorts**: 60 Egypt (`TriALS-0..99`, median depth **623 slices**, spacing `0.91×0.91×0.80 mm`) + 20 China (`TriALS-202..237`, median depth **271 slices**, spacing `0.73×0.73×1.00 mm`). Zero corrupt/missing files; all labels strictly binary `{0, 1}` in `LPS` orientation.
- **6 Empty Venous Cases (7.5%)**: `TriALS-29, 63, 68, 76, 79, 95` — predicting all-zero yields `Dice=1.0`, whereas even a single noisy FP voxel drops case Dice to `0.0` + adds `1 FP`.
- **Extreme Scale Disparity (7 orders of magnitude)**: 183 6-connected lesions (`0.35 mm³` to `2.92 L`; global median `1,532.17 mm³`; China median `27,385.5 mm³` vs Egypt `1,220.5 mm³`, 48.3% of Egypt lesions `<1,000 mm³`).
- **Annotation Dust Discovery**: 7 tiny `<2 mm³` (1–5 voxel) fragments in `TriALS-209/212` vs minimum genuine Egypt lesion `14.44 mm³` (`z_span >= 2`). Filtering `<10 mm³` dust inside instance sampling & Blob Loss prevents training on 1-voxel artifacts.

---

## 2. Proposed Method & Iterative Roadmap

Full literature survey and execution plan live in:
- [docs/RESEARCH_SURVEY.md](docs/RESEARCH_SURVEY.md) — TriALS 2024/2025 leaderboard analysis, 2024–2026 3D SOTA (`ResEnc`, `nnFoundationCNN`, `VISTA3D`, `AGC`), and `evaluate.py` mathematical audit.
- [docs/PROJECT_PLAN.md](docs/PROJECT_PLAN.md) — Complete 12-day plan, Track A/B roadmap, statistical protocol, CVPR report & Q&A blueprint.
- [docs/COLLABORATION.md](docs/COLLABORATION.md) — Two-person Git & parallel GPU workflow for Runze & Yuxiao.

### Core Three-Pillar Innovation (Track A — 100% Venous-Only, Zero External Data)
1. **Multi-Window Radiologist CT Representation + Physics OOD Augmentation** (`src/trials_g02/data/windowing.py`, `nnunet_ext/ood_augment.py`): 3 physical HU channels (`[-20,180]`, `[-160,240]`, `[-300,500]` HU → `[0, 1]`, `noNorm` for zero fold leakage & immunity to `-3024/-2048/+13117` outliers) + synchronized bolus contrast, scanner noise, and axial Z-blur augmentations.
2. **Dust-Filtered Volume-Weighted Instance Sampling + ROI-Scoped Blob Loss** (`nnunet_ext/instance_sampler.py`, `nnunet_ext/blob_loss.py`): Samples foreground patches by 3D lesion instance weighted by $w_i = \mathrm{clip}(\sqrt{V_{\text{median}}/V_i}, 1/3, 3)$ and trains with a local-shell instance Blob Loss + global Dice+CE, giving `<100 mm³` lesions 20×+ stronger boundary gradients than global Dice.
3. **Nested-CV 3D Hysteresis (Seed-and-Grow) + Physical-Prior Post-Processing** (`postprocess/hysteresis.py`, `postprocess/calibrate.py`): Decouples high-confidence lesion detection ($\tau_{\text{seed}}$) from complete boundary delineation ($\tau_{\text{grow}}$) and rejects single-slice/micro-speckle noise, directly optimizing the official 6-metric mean rank without leakage.

*(Optional **Track B** ready in `scripts/08_track_b_pretrain.sh` pending TA approval: Stage-1 Liver-ROI Cropping + Signed Distance Map [AGC, ICLR 2026] and `MIC-DKFZ/nnFoundationCNN` fine-tuning.)*

---

## 3. Repository Structure

```text
ELEC5690-Project/
├── artifacts/               # Frozen 80-case audit CSVs, 5-fold & LOCO splits, experiment_log.csv
├── configs/                 # Declarative experiment ladder (experiments.json)
├── docs/                    # RESEARCH_SURVEY.md, PROJECT_PLAN.md, COLLABORATION.md
├── vendor/trials_eval/      # UNMODIFIED official xmed-lab/TriALS evaluate.py + helpers/
├── src/trials_g02/
│   ├── data/                # audit.py, splits.py, windowing.py, liver_roi.py, prepare_nnunet.py
│   ├── nnunet_ext/          # blob_loss.py, instance_sampler.py, ood_augment.py, dataloader.py, trainers/
│   ├── postprocess/         # hysteresis.py, calibrate.py (Nested 5-Fold CV)
│   ├── eval/                # official_eval.py (strict preflight), diagnostics.py (size bins + bootstrap)
│   └── viz/                 # visualize.py (CVPR overlays & ablation charts)
├── scripts/                 # 01_audit_and_split.sh ... 08_track_b_pretrain.sh
├── docker/                  # Bug-fixed finalproj-group02 Dockerfile, main.py, Model.py
└── tests/                   # 13 fast unit & contract tests (unittest / pytest)
```

---

## 4. Quickstart (Ubuntu 22.04 + Python 3.11 + PyTorch 2.8.0 + CUDA 12.9 Server)

Default server paths configured in `scripts/env.sh`:
- **Repo**: `/mnt/bn/videocut-dreamina/lrz/ELEC5690-Project`
- **Dataset (read-only)**: `/mnt/bn/videocut-dreamina/lrz/hf_models/TriALS` *(auto-detects `Dataset_TriALS/` subfolder if present)*
- **Writable work dir**: `/mnt/bn/videocut-dreamina/lrz/ELEC5690-Project/work`

```bash
cd /mnt/bn/videocut-dreamina/lrz/ELEC5690-Project

# 1. Install PyTorch 2.8.0 (cu129; note nnunetv2 2.8.1 forbids torch 2.9.*) & project dependencies
pip install torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu129
pip install -r requirements.txt
pip install -e .

# 2. Verify unit tests pass (<1s)
python -m unittest discover -s tests -v

# 3. Prepare Dataset501 (raw HU) & Dataset502 (3-ch Multi-Window) + inject frozen 5-fold splits
#    (Override TRIALS_DATA_DIR / TRIALS_WORK_DIR if running on another machine)
bash scripts/02_prepare_nnunet.sh both

# 4. Run equal-budget Fold 0 ablation ladder (or pick one: B0 / B1 / M1 / M2a / M2b / M3)
bash scripts/03_run_ablation.sh B0
bash scripts/03_run_ablation.sh M3

# 5. Run full 5-fold CV (can split folds across Runze & Yuxiao's GPUs)
FOLDS="0 1 2" bash scripts/04_run_5fold.sh M4
FOLDS="3 4"   bash scripts/04_run_5fold.sh M4

# 6. Run official 6-metric eval + leak-free Nested-CV hysteresis calibration + diagnostics
bash scripts/05_eval_and_calibrate.sh M4

# 7. Cross-center OOD stress test: Egypt (60) -> China (20)
bash scripts/06_run_loco_ood.sh B1
bash scripts/06_run_loco_ood.sh M3

# 8. Build, archive, reload, and end-to-end verify `finalproj-group02.tar.gz`
bash scripts/07_build_and_test_docker.sh
```
