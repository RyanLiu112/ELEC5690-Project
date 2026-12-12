# ELEC5690 Group02 — Docker 镜像打包与离线验证指南 (`finalproj-group02`)

本指南供组员（Yuxiao Ye）在本地/实验室机器一键完成最终提交镜像 **`finalproj-group02.tar.gz`** 的打包、离线自检与导出。

- **合规确认**：100% 纯从零训练（Zero External Data / Zero Pretrained Weights）、100% 仅门静脉期（Portal-Venous CT），所有推理权重已预先剥离优化器状态并上传至公开 HuggingFace 仓库（无需 Token）。
- **最终配置**：`docker/src/inference_config.json` 已锁定 80-Case 5-Fold 冠军 3 模型集成（`M5L_mw_500ep + M5L_raw_500ep + M3`，`arith` + `Hyst v3`，`low_vram: true`，官方 `evaluate.py` 实测 **Dice/c = 0.6408**, **Mean6 = 0.6546**）。
- **提交截止时间**：**2026-12-14 (周一) 18:00 HKT**，最终文件命名为 **`finalproj-group02.tar.gz`**。

---

## 0. 环境准备 (Prerequisites)

- **Docker**：Docker Engine $\ge 24$（Linux）或 Docker Desktop（macOS / Windows WSL2），确保 Docker daemon 已启动。
- **磁盘空间**：建议预留 **$\ge 25\text{ GB}$** 可用空间（下载权重 `~5.7 GB` + 解压 `~6.2 GB` + Docker 镜像层 `~10 GB` + 导出 `finalproj-group02.tar.gz` `~7–8 GB`）。
- **GPU**：打包本身**不需要** GPU；若机器有 NVIDIA GPU，可附加 `--smoke-data` 直接跑完整 5-Fold + TTA 推理冒烟测试。

---

## 1. 方式一（推荐）：一键自动下载、校验、打包并导出

```bash
git clone https://github.com/RyanLiu112/ELEC5690-Project.git
cd ELEC5690-Project

# 一键完成：下载 3 个冠军 5-Fold 权重 -> SHA256 校验 -> 解压 -> 构建 linux/amd64 镜像
#          -> 容器内离线自检 (verify_bundle.py) -> 导出 finalproj-group02.tar.gz -> docker load 复验
bash docker/build_for_submission.sh
```

> **网络提示**：如果直接访问 `huggingface.co` 较慢，可切换国内镜像源（完全兼容断点续传）：
> ```bash
> HF_ENDPOINT=https://hf-mirror.com bash docker/build_for_submission.sh
> ```

> **带 3-Case 离线推理冒烟测试（强烈推荐在有 TriALS 数据集的机器上跑一次）**：
> ```bash
> bash docker/build_for_submission.sh --smoke-data /path/to/Dataset_TriALS
> ```
> 脚本会自动挑选 1 例 Egypt 小病灶 (`TriALS-12`) + 1 例 China 大病灶 (`TriALS-202`) + 1 例空扫描 (`TriALS-29`)，以 `--network none` 严格断网运行容器，并自动校验输出掩码严格为二值 `{0, 1}` 且空间尺寸与输入完全一致。

---

## 2. 方式二：分步手动命令 (Manual Step-by-Step)

如果你希望手动控制每一步，在仓库根目录依次执行：

### Step 1：下载并校验 HuggingFace 权重（无需 Token）
权重仓库地址：[`https://huggingface.co/RyanLiu112/ELEC5690-Group02-TriALS-Checkpoints`](https://huggingface.co/RyanLiu112/ELEC5690-Group02-TriALS-Checkpoints)

```bash
mkdir -p weights_hf docker/src/nnUNet_results

# 方式 A：使用 curl（无需额外装包，仅下载冠军集成必需的 3 个模型，共 5.72 GB）
BASE_URL="https://huggingface.co/RyanLiu112/ELEC5690-Group02-TriALS-Checkpoints/resolve/main"
curl -fL -o weights_hf/SHA256SUMS.txt "$BASE_URL/SHA256SUMS.txt"
for f in 01_M5L_mw_500ep_5fold.tar.gz 02_M5L_raw_500ep_5fold.tar.gz 03_M3_mw_250ep_5fold.tar.gz; do
  curl -fL -C - -o "weights_hf/$f" "$BASE_URL/$f"
done

# 校验 SHA256（Linux 用 sha256sum；macOS 用 shasum -a 256）
(cd weights_hf && grep -E "01_|02_|03_" SHA256SUMS.txt | sha256sum -c -)
```

### Step 2：解压权重到 `docker/src/nnUNet_results/`
```bash
for f in weights_hf/01_M5L_mw_500ep_5fold.tar.gz \
         weights_hf/02_M5L_raw_500ep_5fold.tar.gz \
         weights_hf/03_M3_mw_250ep_5fold.tar.gz; do
  tar -xzf "$f" -C docker/src/nnUNet_results/
done

# 确认共解压出 15 个 fold 权重（3 模型 × 5 folds）
find docker/src/nnUNet_results -name "checkpoint_final.pth" | wc -l
```

### Step 3：构建离线 Docker 镜像 (`finalproj-group02`)
仓库根目录和 `docker/` 下均提供了完全一致的 `Dockerfile`（以及自动屏蔽 `weights_hf/` 和文档目录的 `.dockerignore`），直接在根目录执行：

```bash
docker build --platform linux/amd64 -t finalproj-group02 .
```

> 构建最后一步会自动执行 `/user/verify_bundle.py`，逐项检查：
> 1. 100% 纯从零、门静脉期合规；
> 2. CUDA PyTorch 未被 `pip install` 覆盖；
> 3. 自定义训练器 `nnUNetTrainer_TriALS_*` 已成功注册进 `nnunetv2`；
> 4. 3 个模型共 15 个 `checkpoint_final.pth` 完整且 `>50 MB`；
> 5. 逐个模型实测 `nnUNetPredictor.initialize_from_trained_model_folder(..., use_folds=(0,))` 反序列化通过。

### Step 4：导出并复验 `finalproj-group02.tar.gz`
```bash
docker save finalproj-group02 | gzip -1 > finalproj-group02.tar.gz
ls -lh finalproj-group02.tar.gz

# 复验：重新 load 镜像并在完全断网下跑容器自检
docker load -i finalproj-group02.tar.gz
docker run --rm --platform linux/amd64 --network none \
  --entrypoint python finalproj-group02 /user/verify_bundle.py
```

---

## 3. CUDA 基础镜像版本说明 (`BASE_IMAGE`)

默认基础镜像为 **`pytorch/pytorch:2.5.1-cuda12.1-cudnn9-runtime`**，优先保证在学校 TA 评测服务器上最广泛的 NVIDIA 驱动兼容性：

| `BASE_IMAGE` | 最低宿主机 NVIDIA 驱动 | 适用 GPU | 使用方式 |
| :--- | :---: | :--- | :--- |
| **`pytorch/pytorch:2.5.1-cuda12.1-cudnn9-runtime`** *(默认推荐)* | **$\ge 525.60$** | V100 / T4 / RTX 3090 / 4090 / A100 / A6000 / L40 / H100 | 无需传参（默认） |
| `pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime` | $\ge 550.54$ | RTX 3090 / 4090 / A100 / L40 / H100 | `--base-image pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime` |
| `pytorch/pytorch:2.8.0-cuda12.8-cudnn9-runtime` | $\ge 570.26$ | Blackwell (RTX 5090 / RTX PRO 6000) | `--base-image pytorch/pytorch:2.8.0-cuda12.8-cudnn9-runtime` |

---

## 4. 官方 TA 评测运行契约（离线推理测试命令）

官方入口已配置为 `ENTRYPOINT [ "/bin/bash", "/user/run.sh" ]`，接收三个参数 `<test.csv> <input_dir> <output_dir>`：

```bash
# 假设 /path/to/sample 下有：
#   test.csv          (无表头，每行一个病例 ID，例如 TriALS-12)
#   inputs/           (包含 <ID>_0000.nii.gz)
#   predictions/      (空目录，输出严格二值 {0,1} uint8 的 <ID>.nii.gz)

docker run --rm --gpus all --network none \
  -v /path/to/sample:/data \
  finalproj-group02 \
  /data/test.csv /data/inputs /data/predictions
```

---

## 5. 提交前最终检查清单 (Submission Checklist)

- [ ] 镜像名严格为 `finalproj-group02`，导出文件名为 `finalproj-group02.tar.gz`
- [ ] 构建命令指定了 `--platform linux/amd64`（若在 Apple Silicon Mac 上打包尤为重要）
- [ ] 构建末尾 `[verify_bundle] ALL CHECKS PASSED (3 models, 15 checkpoints ready for offline inference).` 通过
- [ ] `docker load -i finalproj-group02.tar.gz` + `--network none` 断网自检通过
- [ ] 若有 TriALS 测试样例，跑过 3-case 断网推理并确认输出掩码仅包含 `{0, 1}` 且与输入尺寸一致
