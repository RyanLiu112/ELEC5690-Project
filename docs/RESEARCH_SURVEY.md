# 深度调研报告：TriALS 往届赛题方案、2024–2026 前沿 3D 分割方法与官方评测机制剖析

> **项目**：HKUST ELEC5690 (26fall) Final Project — Venous-phase Liver Lesion Segmentation (TriALS Task 1)  
> **小组**：Group02（LIU, Runze & YE, Yuxiao）  
> **日期**：2026-12-02  
> **数据与代码核验依据**：TriALS 官方论文 (`arXiv:2605.16572v1`)、官方仓库 (`xmed-lab/TriALS`) 及本地 80 例公开数据集全量审计 (`artifacts/audit_summary.json`)。

---

## 1. 本地 80 例真实数据集全量体检发现（先看事实，再设计方法）

我们在正式设计模型前，先对本地已完整下载的 80 例 `TriALS/Dataset_TriALS` 门静脉期 CT 与标注执行了全量只读审计（代码见 `src/trials_g02/data/audit.py`，完整数据见 `artifacts/dataset_manifest.csv` 与 `artifacts/lesion_instances.csv`），得出 **5 个直接决定算法上限的实测事实**：

| 维度 | 埃及中心（Ain Shams, ID `< 200`） | 中国中心（Sun Yat-Sen, ID `>= 200`） | 全集（80 例） / 关键含义 |
| --- | :---: | :---: | --- |
| **病例数** | 60 例 (`TriALS-0`..`99`, 跳号) | 20 例 (`TriALS-202`..`237`, 跳号) | 80 例，0 缺失，0 空间/affine 异常，全为 `LPS` 方向 |
| **标签编码** | 严格 `{0}` 或 `{0, 1}` | 严格 `{0, 1}` | **重要**：官方 Docker 模板 `Model.py` 写死 `ret == 2`，二分类模型直接沿用必得 0 分！ |
| **空静脉期标签病例** | **6 例** (`29, 63, 68, 76, 79, 95`) | 0 例 | 占 7.5%！这些病例仅在其他期相可见病灶；在官方评测中，空例预测全 0 得 `Dice=1.0`，**多预测 1 个噪点体素就骤降为 `Dice=0.0` + 1 FP** |
| **6 邻接病灶数** | 151 个 | 32 个 | 共 183 个病灶实例 |
| **病灶体积中位数** | **$1{,}220.5\text{ mm}^3$** (IQR `278–4,375`) | **$27{,}385.5\text{ mm}^3$** (IQR `27–321,276`) | **中位体积相差 22 倍**；全集跨度 **7 个数量级**（`0.35 mm³` ~ `2.92 L`），全集中位 **`1,532.17 mm³`** |
| **小病灶占比** | `<100`: 17 个；`100–1k`: 56 个（**48.3% < 1k**） | `<100`: 11 个（其中 7 个为 1–5 体素碎片）；`>=100k`: 11 个 | 埃及与论文中外部 OOD（南方医院 27% `<100 mm³`）均以小病灶为主 |
| **单层碎片发现** | 最小真实病灶 `14.44 mm³`（21 体素，`z_span >= 2`） | `TriALS-209/212` 含 **7 个 1–5 体素（`<2 mm³`）标注碎点** | **关键避坑**：所有 `z_span=1`（9 个）和 `<10 mm³` 碎点均来自这 2 例的 2D 勾画碎屑！采样加权和 Blob Loss 必须过滤 `<10 mm³` 碎点，否则会给 1 体素噪点赋最大权重！ |
| **像素间距中位数** | `[0.909, 0.909, 0.800]` mm | `[0.734, 0.734, 1.000]` mm | 存在显著跨中心分辨率与层厚差异 |
| **Z 轴扫描层数** | `344 – 819` 层（**中位 623 层**） | `196 – 693` 层（**中位 271 层**） | **2.3 倍 FOV 差异**（埃及常含胸腹盆，中国与外部 OOD 南方医院平均 240 层仅含上腹） |
| **CT 强度极值** | Siemens 视野外填充 `-2048` HU，金属伪影达 `+13,117` HU | GE 视野外填充 `-3024` HU | 多厂商填充值与极端伪影严重污染全局 z-score 统计，物理窗宽截断极其必要 |

---

## 2. 官方 `evaluate.py` 与 `calc_metric.py` 逐行数学审计

课程 Section D 规定独立评测使用 `vendor/trials_eval/evaluate.py` 的 **6 项指标各自排名取平均**：
1. `lesion_dice_per_case`：每例计算整个前景掩码的 Dice，再对病例求平均（空对空记 `1.0`）。
2. `lesion_dice`：仅在 `min_overlap = 0.5` 匹配成功的病灶上计算平均实例 Dice（反映**检出病灶的边界贴合度**）。
3. `lesion_precision` & 4. `lesion_recall`：全集汇总 `TP / (TP + FP)` 与 `TP / (TP + FN)`（`min_overlap = 0.5`）。
5. `lesion_precision_greater_zero` & 6. `lesion_recall_greater_zero`：同上，但 `min_overlap = 0`（任意体素重叠即算检出）。

逐行审查官方 `evaluate.py` 和 `helpers/calc_metric.py` 揭示了 **4 条极其关键的提分杠杆**：

1. **66.7% 排名权重是连通域检测指标**：4 项都是基于 `scipy.ndimage.label(pred == 1)`（**3D 6 邻接**）的 micro-averaged 病灶级 Precision/Recall。每例中无论病灶多大（100 万体素还是 20 体素），在 TP/FP/FN 中**权重完全相等（各算 1 个）**！
2. **破碎假阳性惩罚（Fragmentation FP Penalty）**：在 `evaluate.py` 第 59 行，**`FP = num_predicted - num_detected`**，其中 `num_predicted` 是合并前的原始预测连通域数量。这意味着如果把 1 个真实病灶预测断成 2 块不连通碎片，即使两块都与 GT 重叠，`num_detected` 最多为 1，**凭空多吃 1 个 FP**！同理，把 2 个相邻 GT 病灶粘连成 1 块，会**凭空多吃 1 个 FN**。
3. **欠分割的双重惩罚**：`calc_metric.py` 第 400–416 行检查 `overlap_fraction > 0.5`。若单阈值设得过高导致病灶边界收缩、`overlap_fraction` 跌破 0.5，**同一个病灶会同时从 TP 变成 1 个 FP + 1 个 FN**，同时打击 `lesion_precision`、`lesion_recall`、`lesion_dice` 和 `lesion_dice_per_case`！
4. **空静脉期病例的悬崖效应**：在 6 例空静脉期患者（以及留出集可能存在的无静脉可见病灶病例）上，输出全 0 得 `Dice = 1.0, FP = 0`；只要冒出 1 个低置信假阳性孤岛，单病例 Dice 瞬间从 `1.0 → 0.0` 且 `FP += 1`。

---

## 3. 往届 TriALS (MICCAI 2024 / 2025) 与经典病灶挑战赛方法剖析

### 3.1 TriALS 2025 Task 1（门静脉期）全榜单拆解（来自 `arXiv:2605.16572v1` Table S4–S8, S12）

| 排名 | 队伍 / 方法 | 骨架与核心策略 | 外部数据 / 预训练 | Egypt Dice | China Dice | External (OOD) Dice | External Prec / Rec (>0.5) | External Prec>0 / Rec>0 | 关键成败归因 |
| :---: | --- | --- | --- | :---: | :---: | :---: | :---: | :---: | --- |
| **1** | **MIC (DKFZ)** | `ResEnc-L` nnU-Net + **肝脏 ROI 裁剪(+5% margin)** + 多模型集成 + Bootstrap 选型 | MultiTalent (86 数据集预训练) + 5 个肝肿瘤集 (880 例) | **0.791** | **0.721** | **0.750** | **0.346** / 0.215 | 0.519 / 0.323 | **双核压倒性优势**：大规模预训练 + 肝脏 ROI 彻底消除肝外 FP 与 FOV 域偏移 |
| **2** | **WLAI** | 自定义多尺度残差编码器（ConvNeXt + DeepLabV3+ 启发，~31M）in nnU-Net v2 | 3 阶段迁移（MSD Liver → CECT 278 例 → TriALS） | 0.620 | 0.557 | 0.595 | 0.333 / 0.192 | **0.573** / 0.331 | 高 Precision，多尺度感受野有效，小病灶 Recall 偏保守 |
| **3** | **PCLab-HIT** | nnU-Net + **特征对比学习头（InfoNCE）+ 难样本加权** | 仅 TriALS baseline 预训练，**无外部数据** | 0.608 | 0.556 | **0.665** | 0.229 / **0.231** | 0.427 / **0.431** | **无外部数据组最高 OOD Dice 与最高 Recall**！证明针对小/难病灶的损失设计非常有效，但 FP 控制较弱 |
| **4** | **Eagles** | 3D nnU-Net `ResEnc-M` + 5 折 Softmax 集成 | **无外部数据、无预训练** | 0.637 | 0.542 | 0.591 | 0.307 / 0.208 | 0.568 / 0.385 | 仅靠 `ResEnc-M` + 5 折集成就在 External OOD 拿到**总排第 2（Avg Rank 2.82）**，性价比极高 |
| **5** | **PASTA** | 2026 合成数据驱动通用肿瘤基础模型（Off-the-shelf 零样本） | 大规模合成预训练（未微调 TriALS） | 0.700 | 0.499 | 0.513 | 0.177 / 0.200 | 0.374 / 0.423 | 严重 OOD 退化（Egypt 0.700 → Ext 0.513） |
| **6** | **GenBold (GenMI)** | Plain nnU-Net + Dice-Focal 损失 + 强增强（mixup/cutout/直方图匹配）+ CC 滤波 | **无外部数据** | 0.644 | 0.376 | 0.535 | 0.126 / 0.200 | 0.271 / 0.431 | Egypt 不错但 China/External 精度骤降，强合成混合增强伤害跨域精准率 |
| **7** | **SliceNDice** | Residual U-Net + RFA 注意力 | TriALS + LiTS (211 例) | 0.543 | 0.447 | 0.535 | 0.089 / 0.185 | 0.189 / 0.392 | Precision 过低拖垮总排名 |
| **8** | **VoxTell 1.1** | DKFZ 自由文本提示 3D 基础模型（含 TriALS 训练集，零样本推理） | 大规模多模态预训练 | 0.650 | 0.656 | 0.686 | **0.007** / 0.215 | **0.010** / 0.331 | **最惨痛反面教材**：`Dice/case` 高居第 2，但碎噪点极多导致 Prec 归零，排名跌至第 8！ |
| **9** | **Caladan** | MedNeXt-M ($3^3$ 核)，3×50 ep 阶段训练 | 无外部数据 | 0.280 | 0.425 | 0.464 | 0.042 / 0.154 | 0.077 / 0.285 | 训练不足且缺乏 FP 抑制 |

### 3.2 TriALS 2024 补充启示 & 其他顶级病灶挑战赛（LiTS / ULS23 / AutoPET III）
- **IMR（TriALS 2024 第 3）**：三阶段管线（多数据集肝脏分割 → 肝 VOI 内全分辨率 nnU-Net → 去除肝外 FP），直接印证肝脏解剖先验对控 FP 的决定性作用。
- **ViCOROB（TriALS 2024 第 2）**：LiTS 预训练 + 肝伪掩码，并发现调整概率阈值能明显改善病灶检出。
- **Blob Loss（Kofler et al., MIDL 2022 / IPMI 2023）**：针对多实例医学病灶（MS 病灶、肝肿瘤）的实例不平衡问题，对每个连通病灶实例独立计算掩蔽其余 GT 病灶的局部 Dice+BCE，在肝肿瘤实例级 F1 上比标准 Soft Dice 稳定提升 **+3%**。
- **ULS23 & AutoPET III（2024–2025）**：顶级方案共识为 **(1) `ResEnc` 现代残差编码器 + 足够大上下文 patch；(2) 解剖器官先验抑制正常高对比结构假阳性；(3) 双阈值迟滞（Hysteresis）或基于连通域峰值置信度的后处理**。

---

## 4. 2024–2026 比经典 3D nnU-Net v2 更强的最新方法评估

| 方法类别 | 代表工作 | 相对经典 PlainConv nnU-Net v2 的优势 | 在本项目（80 例 + Docker 交付）中的可行性结论 |
| --- | --- | --- | --- |
| **1. 现代残差 CNN 骨架** | **`nnU-Net v2 ResEnc-M / L`** (*nnU-Net Revisited*, Isensee et al., 2024) | 严格基准证实其在 3D CT 分割中显著优于经典 PlainConv，且在仅 80 例从头训练时比多数 3D ViT/SwinUNETR 更稳 | **首选基础骨架（Track A & B 通用）**：`ResEnc-M` 在 24 GB GPU 上训练游刃有余，权重适中 |
| **2. 百万级 3D 预训练底座** | **`MIC-DKFZ/nnFoundationCNN`** (ResEnc-L, ~102M, CC-BY-SA-4.0) & **`nnFoundationViT` (Primus)** (674M) | 在 210 万例 3D 扫描上做 MAE 自监督预训练；`nnFoundationCNN` 专为定位/分割优化，小数据微调只需 200–300 epoch | **`nnFoundationCNN` 为 Track B 顶级选项**（若 TA 允许公开预训练权重）；`nnFoundationViT`（674M，单折 2.7 GB）对 Docker 过重不推荐 |
| **3. 统一 3D CT 基础模型** | **`VISTA3D`** (NVIDIA/MONAI, CVPR 2025)、**`VoCo`**、**`SuPreM`** | `VISTA3D` 原生覆盖肝+肝肿瘤，16–24 GB 即可 MONAI 微调 | Track B 备选（与 `nnFoundationCNN` 二选一，优先 `nnFoundationCNN` 以保持与消融主线同一代码框架） |
| **4. 解剖先验引导** | **Anatomy-Guided Conditioning (`AGC`, Kim et al., ICLR 2026)** | 利用 TotalSegmentator 提取周围器官的**有符号距离图（SDM）**输入网络，显式编码肝包膜边界与内外关系 | **极佳的 2026 前沿创新点（Track B）**：4 通道输入（3 窗宽 + 肝 SDM）+ 肝 ROI 裁剪，同时解决 623 vs 271 层 FOV 偏移与肝外 FP |
| **5. 其他新架构** | **`MedNeXt-M/L`** ($5^3$ 核)、**`SegMamba`** / **`MNet++` (2026)** | 大核或 SSM 建模长程依赖 | `MedNeXt` 对小数据较敏感且 CPU/GPU 偏慢；`SegMamba` 依赖 `mamba-ssm` CUDA 编译，Docker 风险高，不作为主交付架构 |

---

## 5. 针对老师要求与核心痛点的有效提分策略排序

结合 Prof. Xiaomeng Li 在 ELEC5690 课程中的要求（**清晰临床/算法动机 + 真正有原则的创新设计 + 严格等预算消融与统计验证 + 扎实误差分析 + 稳定高分 Docker**），我们按 **ROI（收益/风险比）** 将提分杠杆排为两层：

### 第一层：Track A（100% 仅用 TriALS 80 例静脉期，零外部依赖，绝对合规）
1. **骨架升级（`PlainConv` → `ResEnc-M`）**：立刻提升深层语义表征能力（Eagles 仅凭此项就拿到 External OOD 总排第 2）。
2. **放射科多窗宽物理输入（3 通道 `[-20,180] / [-160,240] / [-300,500]` HU，`noNorm`）+ CT 物理 OOD 域增强**：
   - 彻底免疫 `-3024/-2048/+13117` 厂商极值，且**完全消除折间强度归一化泄露**；
   - 窄肝窗将肝实质内低密度小病灶对比度放大 3 倍以上；
   - 同步模拟跨中心造影剂浓度、扫描仪噪声底和 Z 轴层厚模糊，定向增强未见医院 OOD 泛化。
3. **去噪点体积加权病灶实例采样 + 复合病灶实例 Blob Loss**：
   - 先过滤实测发现的 `<10 mm³`（1–5 体素）标注碎屑，再按 $w_i = \mathrm{clip}(\sqrt{V_{\text{median}}/V_i}, 1/3, 3)$（$V_{\text{median}} = 1532\text{ mm}^3$）按实例采样 patch；
   - 配合掩蔽其余 GT 病灶的 **Compound BlobDiceCE Loss**，使 `<100 mm³` 和 `100–1k mm³` 小病灶获得超过标准 Dice 10 倍以上的有效梯度，直击 `lesion_recall` 与 `lesion_recall_greater_zero`。
4. **嵌套 CV 校准的 3D 迟滞（Hysteresis Seed-and-Grow）+ 物理先验后处理 + 5 折集成**：
   - 高阈值 $\tau_{\text{seed}}$ 扼杀空例/肝外低置信假阳性（保护空例 `Dice=1.0` 与 `precision`），低阈值 $\tau_{\text{grow}}$ 维持完整连通病灶边界（防破碎 FP 与欠分割跌破 `0.5`）；
   - 依据实测最小真实病灶下界（`14.44 mm³`, `z_span >= 2`）过滤单层微噪点（保留高置信微灶救援机制）。

### 第二层：Track B（若 TA 邮件确认允许公开预训练权重/肝脏定位器，直接叠加冲击榜单第一梯队）
5. **Stage-1 轻量肝脏 ROI 裁剪（+15 mm margin）+ 肝脏有符号距离图（AGC, ICLR 2026）**：彻底抹平 623 层 vs 271 层 FOV 偏移 + 清零肝外假阳性 + 推理提速 5–8 倍！
6. **`MIC-DKFZ/nnFoundationCNN`（ResEnc-L 百万级预训练）微调**：用我们相同的 `InstVolBlob_FT250ep` 训练器微调 250 epoch，在小样本（80 例）上突破从头训练的表示上限。
