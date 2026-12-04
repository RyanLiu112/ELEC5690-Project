# 双人协作指南（Group02：Runze Liu & Yuxiao Ye）

本仓库为两人协作而保持**极简、低耦合、零硬编码路径**设计，确保两人在各自机器 / GPU 节点上并行实验而不互相冲突。

---

## 1. 推荐模块分工（减少合并冲突）

| 负责人 | 核心负责目录 | 核心实验与交付职责 |
| --- | --- | --- |
| **Runze** | `src/trials_g02/data/`<br>`src/trials_g02/nnunet_ext/`<br>`scripts/02–04, 06, 08` | 数据准备与预处理；`B0/B1/M1` 消融；5 折 CV Fold `0, 1, 2`；LOCO OOD 训练；论文 Method & Experiments |
| **Yuxiao** | `src/trials_g02/postprocess/`<br>`src/trials_g02/eval/`<br>`src/trials_g02/viz/`<br>`docker/` & `scripts/05, 07` | 官方 6 指标评测与 `experiment_log.csv` 汇总；`M2a/M2b/M3` 消融；5 折 CV Fold `3, 4`；Nested-CV 迟滞校准；Docker 打包压测；论文 Intro/Related Work/Error Analysis & PPT |

*(也可随时按各自 GPU 空闲情况，用 `FOLDS="0 1"` / `FOLDS="2 3 4"` 动态切分同一个实验的折！)*

---

## 2. Git 协作规范

1. **分支约定**：
   - `main`：始终保持测试通过（`python -m unittest discover -s tests -v` 全绿）的稳定版本。
   - 改动代码开短分支：`feat/<name>`（如 `feat/liver-roi`）或 `fix/<name>`，跑通测试后合并回 `main`。
2. **大文件严禁入库（已由 `.gitignore` 保护）**：
   - **禁止提交**：`.nii.gz`、`.npz`、`.pth`、`work/`、`nnUNet_*`、`finalproj-group02.tar.gz`。
   - **必须提交**：代码、`configs/`、`docs/`、`artifacts/*.json`、`artifacts/*.csv`（包括更新后的 `artifacts/experiment_log.csv`）。
3. **跨机器零路径冲突**：
   - 服务器默认路径已配在 `scripts/env.sh`（仓库 `/mnt/bn/videocut-dreamina/lrz/ELEC5690-Project`，数据 `/mnt/bn/videocut-dreamina/lrz/hf_models/TriALS`，自动识别子目录 `Dataset_TriALS/`）。
   - 在其他机器（如本机 Mac 或另一台 GPU 机器）只需覆盖环境变量：
     ```bash
     export TRIALS_DATA_DIR=/your/path/to/TriALS
     export TRIALS_WORK_DIR=/your/writable/storage/work
     ```

---

## 3. 并行跑 5 折 CV 并合并 OOF 评测的标准流程

假设 Runze 跑 Fold `0 1 2`，Yuxiao 跑 Fold `3 4`：

```bash
# Runze 的 GPU 机器：
FOLDS="0 1 2" bash scripts/04_run_5fold.sh M4

# Yuxiao 的 GPU 机器：
FOLDS="3 4" bash scripts/04_run_5fold.sh M4
```

跑完后只需把 Yuxiao 机器上 `nnUNet_results/<DS>/<Trainer>/fold_3` 和 `fold_4` 目录同步到汇总机（或共享云盘），即可一键执行：

```bash
bash scripts/05_eval_and_calibrate.sh M4
```

脚本会自动收集全部 5 折（80 例 OOF），完成官方 `evaluate.py` 原始评测 + 零泄露嵌套 CV 3D 迟滞校准 + 病灶体积分层诊断。

---

## 4. 实验记录与数字一致性原则

- 每跑完一组实验，立刻将 `ranked_6_metrics.json` 中的精确数字填入 `artifacts/experiment_log.csv` 并提交 Git。
- 写 CVPR 报告和 PPT 时，**所有表格与柱状图数字必须直接来自 `artifacts/experiment_log.csv` 和官方 `metrics.csv`**，杜绝手抄错位。
