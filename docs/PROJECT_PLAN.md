# ELEC5690 Final Project 详细执行计划（Group02）

**题目**：Metric-Aligned & Domain-Robust 3D Liver Lesion Segmentation on Multi-Centre Venous-Phase CT  
**小组**：Group02 — LIU, Runze & YE, Yuxiao  
**提交截止**：2026-12-14 18:00 HKT（Canvas：CVPR 2027 报告 PDF + PPT + `finalproj-group02.tar.gz` 云盘链接）  
**口头展示**：2026-12-15 08:57–09:04（5 分钟演讲 + 2 分钟 Q&A）

---

## 1. 评分结构与目标拆解

| 评分项 | 权重 | 目标与执行原则 |
| --- | :---: | --- |
| **Written Report** | **35%** | 严格使用 **CVPR 2027 模板**（正文 $\le 8$ 页，不含参考文献和附录）。正文自足，突出“基于真实数据与指标剖析的问题定义 → 三个正交创新模块 → 严格等预算消融 + 跨中心 OOD 验证 + 配对统计显著性 + 2D/3D 误差剖析”。 |
| **Independent Evaluation** | **30%** | 助教在未公开 ID + OOD 留出集上运行 `finalproj-group02` 镜像，使用官方 `evaluate.py` 对 **6 项病灶级指标**分别排名后求平均名次 $R$，得分 $= 60 + 40 \times \frac{N-R}{N-1}$。**底线：100% 可执行零报错；目标：稳冲 Top 3**。 |
| **Oral Presentation** | **35%** | 5 分钟讲透核心故事（演讲与 PPT 50% + Q&A 50%）。量化结果全部使用官方 6 项指标，并与报告数字逐位一致。 |

---

## 2. 迭代式方法设计（支持从 3D nnU-Net v2 起步平滑演进，双轨兼容 TA 政策）

整套代码仓围绕 **nnU-Net v2 模块化扩展架构**搭建，所有消融与升级共享同一套**冻结的患者级分层 5 折划分**（每折严格 64 训 / 16 验 = 12 埃及 + 4 中国，见 `artifacts/splits_5fold.json`）与同一套**未修改的官方评测脚本**（`vendor/trials_eval/evaluate.py`）。

### 2.1 实验演进阶梯（configs/experiments.json）

| 迭代阶段 | 实验代号 | 骨架 & 数据集 | 创新改动（单一变量递增） | 验证目的 | 单折估算耗时 (RTX 4090 / A100) |
| :---: | :---: | --- | --- | --- | :---: |
| **Iter 1** | **`B0`** | `PlainConv` (`Dataset501`, 原始 HU CT) | 官方模板标准 3D nnU-Net v2（250 ep） | 与官方模板对齐的经典基线 + 跑通全链路 Docker | ~1–1.5 h |
| **Iter 2** | **`B1`** | **`ResEnc-M`** (`Dataset501`, 原始 HU CT) | 升级现代残差编码器（*nnU-Net Revisited*） | 验证强现代 CNN 骨架基线增益 | ~2–2.5 h |
| **Iter 3** | **`M1`** | `ResEnc-M` (`Dataset502`, 3 通道多窗宽 `noNorm`) | **创新 1**：放射科 3 窗宽物理归一化 + CT 物理 OOD 增强（造影剂/噪声/Z 轴层厚模糊） | 验证物理窗宽与跨中心 OOD 增强增益 | ~2–2.5 h |
| **Iter 4a** | **`M2a`** | `ResEnc-M` (`Dataset502`) | **创新 2 消融**：M1 + 病灶实例**均匀采样**（过滤 `<10 mm³` 标注碎屑） | 分离“按实例采样”本身的独立贡献 | ~2–2.5 h |
| **Iter 4b** | **`M2b`** | `ResEnc-M` (`Dataset502`) | **创新 2 消融**：M1 + 病灶实例**逆平方根体积加权采样**（`clip(sqrt(1532/V_i), 1/3, 3)`） | 检验额外偏向小病灶是否进一步提升 Recall | ~2–2.5 h |
| **Iter 5** | **`M3`** | `ResEnc-M` (`Dataset502`) | **创新 2 完整版**：M2b + **复合病灶实例 Blob Loss**（掩蔽其余 GT 实例） | 检验实例级梯度对齐对小病灶 Recall 与 `lesion_dice` 的增量 | ~2.5–3 h |
| **Iter 6** | **`M4`** | **`M3`（500 ep × 5 折全量）** | **创新 3**：**嵌套 5 折 CV 校准的 3D 迟滞阈值（Seed-and-Grow）+ 物理先验滤波** + **5 折集成** | Track A 最终交付模型（80 例全量 OOF 评测 + 5 折集成进 Docker） | 5 折 × ~4.5 h *(双人并行 1 天跑完)* |
| **OOD 测试** | **`LOCO`** | `B1` vs `M3/M4`（Egypt 60 → China 20） | 仅用埃及 60 例训练，在完全未见的中国 20 例（22 倍体积差 + 2.3 倍层数差）盲测 | 模拟助教未公开 OOD 留出集的硬核跨域泛化证明 | 2 组 × ~2.5 h |
| **Track B1** *(待 TA 确认)* | **`TB1_LiverSDM`** | `ResEnc-M` (`Dataset503`, 4 通道) | TotalSegmentator-fast 肝脏 ROI 裁剪（+15 mm）+ **肝脏有符号距离图（AGC, ICLR 2026）** | 消除 623 vs 271 层 FOV 偏移 + 清除肝外 FP + 推理提速 5–8 倍 | 5 折 × ~2.5 h *(裁剪后体素骤减)* |
| **Track B2** *(待 TA 确认)* | **`TB2_nnFoundation`** | **`MIC-DKFZ/nnFoundationCNN`** (ResEnc-L) | 210 万扫描预训练权重 + `InstVolBlob_FT250ep`（LR=`1e-3`）微调 | 小数据（80 例）表示上限突破 | 5 折 × ~3 h |

> **关键方法论守则（保证论文评审和 Q&A 零破绽）**：
> 1. **严格等预算消融**：`B0 → B1 → M1 → M2a → M2b → M3` 在 Fold 0 上全部使用完全相同的 `250 epochs`、固定种子、滑窗参数和默认 `0.5` argmax 评测，确保每一次涨点归因清晰。
> 2. **零数据泄露**：(a) 所有划分按患者冻结（每折精确 12 埃及 + 4 中国）；(b) `Dataset502` 采用固定物理 HU 窗宽（`noNorm`），完全不依赖全数据集统计量；(c) 3D 迟滞后处理超参 $(\tau_{\text{seed}}, \tau_{\text{grow}}, V_{\min}, z_{\min})$ 严格采用 **Nested 5-Fold CV**（用其余 4 折 OOF 寻优，应用到第 5 折），绝不在评估集上调参。
> 3. **如果某个改动无正增益怎么办？**：如实写入消融表并分析原因，交付模型只保留在嵌套 CV 6 项综合排名中真正有效（且不破坏 Precision）的组合——科学诚信在 Prof. Li 的课程中权重极高。

---

## 3. 验证、统计与可视化清单（直接对应 CVPR 论文图表）

1. **主结果表（Table 1，80 例全量 OOF）**：对比 `B0`（PlainConv 5 折或基准）、`B1`（ResEnc-M 5 折）、`M4`（Track A 完整 5 折 + 迟滞后处理），以及可选 `Track B`，完整汇报官方 `evaluate.py` 的 **6 项指标 + 课程公式平均名次**。
2. **逐步消融表（Table 2，Fold 0 等预算 250 ep）**：`B0 → B1 → M1 → M2a → M2b → M3 → M3+Hysteresis`，一目了然展示每个模块对 6 项指标的贡献。
3. **跨中心 OOD 压力测试表（Table 3，Egypt 60 → China 20）**：证明多窗宽 + OOD 物理增强 + 实例优化在未见医院/设备上的抗退化能力。
4. **病灶尺寸分层召回率图（Fig. 2）**：按 `<100`、`100–1k`、`1k–10k`、`>=10k mm³` 绘制 Baseline vs Proposed 召回率柱状图（来自 `diagnostics.py`），直观证明小病灶漏检改善。
5. **患者配对统计检验**：使用 `paired_bootstrap_ci`（2,000 次自助重采样）汇报 `M4 - B1` 在 `lesion_dice_per_case` 上的均值差、95% 置信区间及 Wilcoxon 符号秩检验 $p$ 值，并分列埃及（60 例）与中国（20 例）子群表现及 6 例空静脉期病例的特异性（全 0 正确率）。
6. **定性与失败案例剖析（Fig. 3 & Fig. 4）**：用 `visualize.py` 导出至少 4 组典型病例：(a) 小病灶成功检出对比；(b) 空例/肝外假阳性被 3D 迟滞消除对比；(c) 真实失败案例（如 `<100 mm³` 低对比微灶或邻近门静脉血管误检），配 3D ITK-SNAP 对比截图。

---

## 4. Docker 打包与 0 失误验收方案（`finalproj-group02`）

已在本仓库 `docker/` 目录中修复官方 `xmed-lab/TriALS/docker/template` 的全部 5 处隐患：
- **修复 `ret == 2` 致命 Bug**：实测 TriALS 静脉标签为 `{0, 1}`，二分类模型必须输出 `1`（病灶）和 `0`（背景），否则全 0 得 0 分。
- **精简镜像体积与依赖**：使用 Ubuntu 22.04 + Python 3.11 的官方 PyTorch `-runtime` 镜像（默认 `pytorch:2.8.0-cuda12.8-cudnn9-runtime`，按 TA 宿主机驱动可无缝切换 `2.6.0-cuda12.4-cudnn9-runtime`）并移除 `mamba-ssm` 编译依赖，构建快、体积小、零编译报错。
- **修复 `main.py` 漏写 `raise`** + 清洗 CSV 空行/空白 + 强制断言输出 shape 与 `{0, 1}` uint8。
- **自适应 GPU / CPU 策略**：CUDA 可用时自动启用 **5 折集成 + 镜像 TTA**；无 GPU 环境自动回退单折无 TTA 防超时。
- **强制端到端压测脚本（`scripts/07_build_and_test_docker.sh`）**：必须完成 `docker build --platform linux/amd64` → `docker save | gzip -1 > finalproj-group02.tar.gz` → 删除镜像后 `docker load -i` 重新加载 → 用 **3 类真实病例（埃及小病灶 `TriALS-12` + 中国大病灶 `TriALS-202` + 空静脉期 `TriALS-29`）** 跑通官方 `docker run` 并接 `vendor/trials_eval/evaluate.py` 校验！

---

## 5. 12 天倒计时排期（2026-12-02 → 2026-12-15）

| 日期 | 里程碑 | Runze（模型与训练主线） | Yuxiao（评测、分析、Docker 与写作主线） |
| --- | --- | --- | --- |
| **12-02** | **环境就绪 + TA 政策落地** | 确认 GPU 服务器与共享存储；发送 TA 询问邮件；跑通 `02_prepare_nnunet.sh`（Dataset501 & 502） | 拉取仓库并跑通全部单元测试；配好 `medpy>=0.5.2` + `scipy==1.14.1` (`<1.15`) 评测环境；提前验证 `B0` 1 折短跑 + 假权重 Docker 冒烟测试 |
| **12-03 ~ 12-05** | **等预算 Fold 0 消融阶梯** | 跑完 `B0, B1, M1`（Fold 0, 250 ep） | 跑完 `M2a, M2b, M3`（Fold 0, 250 ep）；用 `official_eval.py` 与 `diagnostics.py` 汇总消融表 |
| **12-06 ~ 12-08** | **全量 5 折 CV + OOD + Track B** | 跑 `M4`（或若 TA 批准则跑 `TB1/TB2`）的 Fold `0, 1, 2` + `LOCO` 实验 | 跑 `M4` 的 Fold `3, 4` + 强基线 `B1` 5 折对照（或同步跑 `TB1` 肝脏掩码提取与预处理） |
| **12-09** | **嵌套 CV 校准 + 全套实验冻结** | 锁定最终交付权重与 `inference_config.json` | 跑完 `05_eval_and_calibrate.sh`、Bootstrap 95% CI、尺寸分层分析与所有定性 2D/3D 对比图 |
| **12-10 ~ 12-11** | **Docker 终版压测 + 论文初稿** | 负责 CVPR 2027 报告 **Method + Experiments** 撰写 | 跑完 `07_build_and_test_docker.sh` 终版压测并上传云盘验证可下载；负责 **Intro + Related Work + Error Analysis** |
| **12-12 ~ 12-13** | **论文精修 + PPT 与 Q&A 演练** | 全文逐数字校对（CSV ↔ 报告 ↔ PPT）；完成 8 页内排版编译 | 制作精炼 9 页 `.pptx`；两人计时演练（严控 4 分 45 秒内）并模拟 Q&A |
| **12-14 / 12-15** | **正式提交与答辩** | **12-14 18:00 前**提交 Canvas 三件套（提前 3 小时留余量） | **12-15 08:57** 准时现场答辩 |

---

## 6. CVPR 2027 报告（8 页）与 5 分钟答辩蓝图

### 报告结构（8 页正文，不含 Refs & Appendix）
- **Sec. 1 Introduction (1.0 p)**：肝病灶临床意义 → 真实 80 例数据审计揭示的三大痛点（22 倍跨中心尺寸差 / 623 vs 271 层 FOV 差 / 空例与 66.7% 检测排名博弈）→ Teaser 图 → 三点贡献。
- **Sec. 2 Related Work (0.75 p)**：3D 医学分割架构（nnU-Net v2 / ResEnc / 基础模型微调）、病灶实例不平衡学习（Blob Loss / 对比学习）、多中心域泛化与解剖引导（AGC）。
- **Sec. 3 Methodology (2.25 p)**：框架总图 → 3.1 多窗宽物理表示与 CT OOD 增强 → 3.2 去噪点实例采样与复合 Blob Loss 公式 → 3.3 指标对齐的 3D 迟滞与物理先验后处理（+ 可选 Track B 肝 ROI/SDM 或 `nnFoundationCNN`）。
- **Sec. 4 Experiments (3.5 p)**：4.1 数据统计与零泄露 5 折/LOCO 协议 → 4.2 80 例 OOF 主表（6 项官方指标 + 平均排名 + Bootstrap CI）→ 4.3 Fold 0 等预算消融表 → 4.4 病灶尺寸分层与空例分析 → 4.5 Egypt→China OOD 压力测试 → 4.6 2D/3D 定性与失败案例分析 → 4.7 推理耗时与 Docker 效率。
- **Sec. 5 Conclusion & Limitations (0.5 p)**：总结、局限性（如 80 例规模、极微 `<50 mm³` 等密度病灶瓶颈）与未来方向。

### 5 分钟答辩高频 Q&A 预案（占答辩 50% 分数！）
1. **为什么不用现成 3D 基础模型零样本（如 VoxTell / PASTA）？** → 引用 TriALS 论文实测：VoxTell 零样本 `Dice/case = 0.686` 但 `Prec = 0.007`（肝外碎噪点过多），PASTA 在 External 掉到 `0.513`，说明必须结合病灶级精度约束与域适配。
2. **为什么同时改采样和加 Blob Loss，缺一个行不行？** → 指向 `M2a / M2b / M3` 消融表：采样解决小病灶“进不进 patch”，Blob Loss 解决大小病灶同 patch 共存时的梯度淹没；且通过实测过滤 `<10 mm³` 标注碎屑避免学到噪点。
3. **3D 迟滞阈值会不会过拟合验证集？** → 所有后处理超参均通过严格 **Nested 5-Fold CV**（4 折寻优、第 5 折盲测）验证，并在 Egypt→China 跨中心 OOD 上检验了稳定性。
4. **如何处理 6 例空静脉期病例和跨中心 FOV 差异？** → 解释 `tau_seed` 置信度门控如何把空例从 0 分拉回 1.0，以及多窗宽物理归一化 + OOD 物理增强（和可选肝脏 ROI）如何抵御 623 vs 271 层及多厂商 HU 差异。
