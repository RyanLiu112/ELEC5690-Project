# ELEC 5690 Final Project — Group 02 Oral Presentation Script (7 Minutes)

- **Date & Time**: Tuesday, Dec 15, 2026 | `08:57–09:04 HKT` (Strict 7-minute slot)
- **Speakers & Individual Contribution Split**:
  - **Part 1 — Yuxiao Ye (~25% contribution | Slides 1–4 | `0:00–2:00`, 2.0 min)**: Clinical background, fair-ranking compliance, 80-scan read-only dataset audit, baseline diagnosis & starter Docker `ret == 2` bug verification.
  - **Part 2 — Runze Liu (~75% contribution | Slides 5–12 | `2:00–7:00`, 5.0 min)**: End-to-end pure from-scratch framework, dual CT representations & physics OOD augmentation, dust-filtered instance sampling & ROI convex Blob Loss, multi-scale 500-epoch & native Global-FOV `3d_lowres` backbones, exact memoized Nested-CV 3D Hysteresis v3, negative ablations, 80-case 5-fold leaderboard, zero-shot Egypt→China LOCO OOD discovery, offline Docker verification & individual contributions summary.
- **Deliverables**:
  - Beamer PDF: `presentation/ELEC5690_Group02_Beamer.pdf`
  - Widescreen 16:9 PowerPoint (with embedded per-slide speaker notes): `presentation/ELEC5690_Group02_Final_Presentation.pptx`

---

## Part 1 — Yuxiao Ye (`0:00–2:00`, Slides 1–4)

### Slide 1 — Title & Headline Gains (`0:00–0:20`, ~45 words)
> Good morning Professor and TAs. We are Group 02, Yuxiao Ye and Runze Liu. Today we present our strictly from-scratch, portal-venous-only 3D liver lesion segmentation framework for TriALS Task 1. I will cover the clinical background, dataset audit, and baseline findings before handing over to Runze for our core methodology and full results.
- *(中文提示：简短打招呼、点明 100% 纯从零训练 + 仅门静脉期，预告分工：我讲 Part 1 背景与审计，Runze 讲 Part 2 核心方法与实验。)*

### Slide 2 — Clinical Motivation & Fair-Ranking Protocol (`0:20–0:50`, ~75 words)
> Portal venous-phase CT is the clinical workhorse for staging liver tumors and planning resection, yet single-center 3D models degrade sharply when deployed on unseen hospitals. Following the updated course rules, our entire pipeline uses strictly the 80 public venous-phase scans with zero external datasets and zero publicly pretrained weights, evaluated on the unmodified official scorer. Notice on the right that four of the six ranked metrics score six-connected lesion detection—meaning a stray two-voxel false positive hurts precision just as heavily as a missed hepatic mass.
- *(中文提示：强调临床多中心泛化痛点 + 100% 遵守最新助教政策“零外部数据/零预训练权重/官方未修改评估脚本” + 6 项指标里有 4 项是 6 连通病灶检测，2个体素的假阳性碎片就会重创精度。)*

### Slide 3 — Read-Only Audit of All 80 Public TriALS Scans (`0:50–1:25`, ~85 words)
> Before training any model, we audited all 80 training scans—60 from Egypt and 20 from China—and uncovered four coupled challenges. First, the 183 ground-truth lesions span seven orders of magnitude, with a 22-fold median volume gap between centers plus seven sub-two-cubic-millimeter annotation fragments in China. Second, Egyptian scans cover chest to pelvis at a median of 623 slices, more than double China's 271 slices. Third, six Egyptian scans have zero visible venous lesions, creating an all-or-nothing Dice cliff. Finally, intensity values range from minus three thousand to over thirteen thousand Hounsfield units.
- *(中文提示：指着两张直方图讲 4 个硬核发现：22倍体积差 + 7个 <2mm³ 标注灰尘；2.3倍轴向视野差 623 vs 271层；6例全空扫描；极端 HU 值。)*

### Slide 4 — Baseline Failure Diagnosis & Docker Template Bug Fix (`1:25–2:00`, ~85 words)
> These four shifts explain why vanilla 3D nnU-Net struggles. On Fold 0, standard PlainConv emits 85 components for only 30 true lesions, yielding a strict precision of just 0.15, while across all 80 cases our ResEnc-M baseline solves only one of six empty scans. Equally important, auditing the starter Docker template uncovered a fatal bug: `Model.py` hardcoded `ret == 2` from multi-class LiTS templates, which outputs all-zero masks on binary TriALS labels. We fixed this to verified binary uint8 output with automated tests. I will now hand over to Runze to present our core design and experiments.
- *(中文提示：讲清 vanilla baseline 为何翻车，点出 starter Docker `ret == 2` 会输出全零的致命 bug 及我们已修复并通过单元测试；自然交接给 Runze。)*

---

## Part 2 — Runze Liu (`2:00–7:00`, Slides 5–12)

### Slide 5 — End-to-End Pure From-Scratch Framework (`2:00–2:35`, ~80 words)
> Thank you, Yuxiao. To address every failure mode we audited without external tools, I designed a three-stage pure from-scratch framework. First, we feed two complementary CT streams—adaptive raw Hounsfield units and radiologist three-channel multi-window images with CT physics augmentation. Second, we train multi-scale residual encoders using dust-filtered instance sampling and an ROI-scoped convex Blob Loss, alongside a whole-abdomen low-resolution context network. Third, we fuse complementary probability maps and decode strictly binary masks with an exact component-memoized Nested-CV 3D Hysteresis decoder.
- *(中文提示：顺着主架构图从左到右一气呵成讲三步：双输入表示 → 实例感知与多尺度/全局视野训练 → 集成融合与精确记忆化 3D 滞后解码。)*

### Slide 6 — Dual Representations, Instance Sampling & Convex Blob Loss (`2:35–3:15`, ~95 words)
> On the input side, raw HU foreground z-scoring preserves cross-scanner calibration stability, while three zero-leakage linear windows amplify subtle hypodense liver contrast under simulated bolus-timing, quantum-noise, and slice-thickness shifts. For small-lesion imbalance, our custom dataloader filters out the seven annotation dust fragments below ten cubic millimeters and samples instances by inverse square-root volume at zero runtime overhead. In the loss, computing per-lesion Dice and BCE inside a six-voxel local shell boosts small-lesion gradients over twentyfold. Crucially, using convex weighting instead of unnormalized addition eliminates a 1.5x positive-patch gradient bias, lifting sub-100 cubic millimeter Fold-0 recall from zero to five out of five.
- *(中文提示：点出三个设计亮点：双流互补、去灰尘零开销实例采样、以及“凸组合 vs 直接相加”的 Blob Loss 科学发现。)*

### Slide 7 — Multi-Scale Backbones, Native Global FOV & Hysteresis v3 (`3:15–3:55`, ~95 words)
> Because small 128-cubed patches cannot distinguish liver from distant abdominal organs, we scale full-resolution ResEnc-L models to over triple the 3D field of view and train them to 500 epochs, paired with a compact ResEnc-M for scale diversity. To replace prohibited external organ segmenters, I also introduced a purely from-scratch low-resolution network spanning the whole abdomen—providing native hepatic context that doubles raw precision. At decoding, 3D Hysteresis v3 decouples seed confidence from contour growth, bridges one-voxel diagonal tumor cracks, removes our earlier rescue-bypass flaw, and memoizes unique component subsets for an 800-fold speedup enabling leak-free five-fold Nested CV.
- *(中文提示：突出我们替代 TotalSegmentator 的纯从零创新——全局视野 `3d_lowres` 网络；以及 800 倍加速的精确记忆化嵌套交叉验证滞后解码。)*

### Slide 8 — Diagnostic Error Analysis & Instructive Negative Findings (`3:55–4:35`, ~90 words)
> Every architectural choice was validated quantitatively, including three clean negative results that guided our scaling budget. As shown on the left, scaling to large-FOV ResEnc-L slashes raw false positives from 64 down to 26 and clears the empty scan before post-processing. Conversely, unnormalized additive Blob Loss inflated raw false positives and dropped case Dice by six points. Scaling further to ResEnc-XL achieved peak detected-lesion Dice at 0.841, yet overfit 64-scan training folds and dropped five points in mean score. Similarly, TopK-10% hard-negative cross-entropy reduced detection recall on both streams, so we kept ResEnc-L and promoted low-resolution global context instead.
- *(中文提示：展示严谨科研态度——不仅讲涨点，更展示 3 个干净的负向消融（Additive Blob、ResEnc-XL 过拟合、TopK-10% 掉召回），解释为何选择当前最优架构。)*

### Slide 9 — Full 80-Case 5-Fold Pure From-Scratch Results (`4:35–5:20`, ~100 words)
> Here is our complete five-fold pooled out-of-fold benchmark across all 80 scans and 183 lesions—74 evaluated runs in total, all under strict leak-free Nested CV. Extending ResEnc-L raw HU to 500 epochs lifts single-model mean score to 0.6423. Fusing our native low-resolution global-FOV model triples strict precision to 0.6640, and the four-model multi-FOV ensemble solves all six empty venous scans perfectly. Overall, our three-model champion combining both 500-epoch large-FOV specialists with ResEnc-M achieves our highest case Dice at 0.6408 and highest six-metric mean at 0.6546—a twelve-point gain over baseline winning on 55 of 80 patients with Wilcoxon p equals 2.8 times ten to the minus five.
- *(中文提示：指着表底绿色高亮行念核心成绩：80例5折全量严格嵌套交叉验证，Case Dice 0.5174 → 0.6408 (+12.35%, p=2.8e-5)，Mean6 0.4919 → 0.6546；加入原生 LowRes 后 6/6 全空扫描完美零假阳、严格精度翻 3.31 倍到 0.6640。)*

### Slide 10 — Cross-Center Zero-Shot OOD Transfer (LOCO) (`5:20–5:55`, ~85 words)
> To test unseen-hospital generalization directly, we trained purely on the 60 Egyptian scans and evaluated zero-shot on all 20 unseen Chinese scans, touching zero Chinese labels. Transferring a single Egypt-calibrated Hysteresis v3 rule multiplies raw-HU ResEnc-L strict precision by 25.7 times—from 0.012 to 0.316—while one-voxel closing reconnects fractured giant tumors and raises strict recall by over nine points. Strikingly, fixed physical multi-windowing degrades sharply under unseen scanner shifts, whereas foreground-percentile z-scoring on raw HU adapts cleanly to reach 0.500 mean score—explaining why pairing both representations hedges in-distribution contrast against out-of-distribution drift.
- *(中文提示：这是非常有发表价值的 OOD 发现：零样本跨中心迁移精度暴涨 25.7 倍且召回反升 9.4%；更重要的是解释了为何 Raw HU 自适应归一化在未见医院比固定物理窗稳健得多。)*

### Slide 11 — Pareto Frontier & Offline Docker Verification (`5:55–6:25`, ~70 words)
> Plotting all 74 eighty-case runs on the Precision-Recall frontier confirms that while a learned pure-physics connected-component reranker pushes single-model precision above 0.82, Hysteresis v3 dominates balanced six-metric ranking. Our final Docker image `finalproj-group02` packages the three-model champion with sequential low-VRAM loading and the exact converged Hysteresis v3 parameters, emitting verified binary uint8 NIfTI volumes. All 21 deterministic unit tests and 197 verified official evaluations are publicly reproducible in our repository.
- *(中文提示：简明交代最终 Docker 交付状态：3 模型冠军集成 + `low_vram` 显存安全 + 严格 `{0,1}` uint8 输出 + 21 项单元测试全部通过 + 197 条验证记录全部开源可复现。)*

### Slide 12 — Individual Contributions & Key Takeaways (`6:25–7:00`, ~75 words)
> Finally, we summarize individual contributions clearly: I contributed roughly 75 percent—leading the technical design, custom sampling and convex Blob Loss, multi-scale 500-epoch, low-resolution, and LOCO experiments, exact memoized Hysteresis v3, Docker inference engine, figures, and manuscript—while Yuxiao contributed roughly 25 percent across clinical background, NIfTI verification, vanilla baseline and Docker bug validation, and Part 1 presentation. In summary, pure from-scratch metric-aligned design achieves 0.6408 case Dice, perfect empty-scan specificity with native global FOV, and 25.7-fold zero-shot OOD precision gain. Thank you, and we welcome your questions!
- *(中文提示：清晰、坦诚、自然地陈述约 75% / 25% 个人贡献分工，并收束三个核心结论，微笑致谢进入 Q&A。)*

---

## Likely Q&A Defense Prep (Quick Reference)
1. **Q: Why did you choose the 3-model ensemble (`L500-Raw + L500-MW + M3`) for Docker instead of the 4-model Multi-FOV ensemble (`+ LowRes`)?**
   - **A:** The 3-model champion achieved our highest overall 80-case `Dice/case` (`0.6408` vs `0.6305`), highest `Mean6` (`0.6546` vs `0.6475`), stronger strict recall (`0.4809` vs `0.4536`), and lower statistical variance (`p=2.8e-5`, `55/5/20`), while saving ~25% inference time inside the offline Docker container. Meanwhile, `C1_LowRes` remains a valuable pure from-scratch discovery for ultra-high precision (`0.6640`) and `6/6` empty specificity.
2. **Q: Why did `LOCO M5L_mw` drop so much on unseen China compared to `LOCO M5L_raw`?**
   - **A:** Fixed linear HU windows (`[-20, 180]`) encode absolute Hounsfield thresholds; when an unseen hospital uses a slightly different venous bolus delay or scanner reconstruction kernel, the entire liver intensity shifts inside the narrow window. In contrast, nnU-Net's foreground-clipped z-scoring on Raw HU normalizes relative contrast statistics, making it far more resilient to unseen calibration offsets.
3. **Q: Why is sub-100 mm³ recall 0.000 in the final 80-case champion table when Fold-0 Blob Loss reached 5/5 raw?**
   - **A:** At raw argmax (`M3`), Blob Loss indeed boosts tiny-lesion recall dramatically (`5/5` on Fold 0), but unweighted 6-connected precision penalizes tiny noisy fragments heavily across all 80 scans. Therefore, leak-free Nested CV automatically selects `V_min = 80 mm³` to maximize the 6-metric mean rank—trading a few sub-80 mm³ detections for a 3× surge in overall precision and a +12.4% gain in case Dice.
4. **Q: How did you guarantee zero data leakage and 100% TA policy compliance?**
   - **A:** Every 80-case post-processing score uses strict outer 5-fold Nested CV (calibrating on 64 cases, decoding 16 held-out cases), LOCO touches zero Chinese images/labels during training or calibration, all pretrained/external code was removed and verified via automated tests (`test_champion_production_inference_config_pure_scratch` enforces strictly `Dataset501`/`Dataset502`), and every score comes from unmodified `vendor/trials_eval/evaluate.py`.
