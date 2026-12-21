# 4 实验结果与分析

本章给出 OBR-DG 的实验设置、评价协议和正文实验表格设计。所有实验均遵循严格单源域泛化原则：每次训练只使用一个源域数据集，目标域不参与训练、调参、早停或 checkpoint 选择。目标域测试结果仅用于最终报告和冻结模型后的分析。

## 4.1 数据集及预处理

### 4.1.1 数据集

本文使用三个 RGB-T 行人检测数据集：LLVIP、CVC-14 和 Aligned-FLIR。三者在采集平台、光照条件、场景结构和模态对齐质量上存在明显差异，适合构建跨数据集泛化评价。

| 数据集 | 场景特点 | 模态对齐 | 主要光照条件 | 原始类别 | 本文正类 | 本文用途 |
|---|---|---|---|---|---|---|
| LLVIP | 固定监控场景 | 严格对齐 | 主要低照度 | pedestrian | person | Protocol A 源域 / Protocol B 目标域 |
| CVC-14 | 车载行人场景 | 弱对齐 | 日间 + 夜间 | pedestrian | person | 两个主协议中的困难目标域 |
| Aligned-FLIR | 车载热成像场景 | 公开版本对齐 | 日间 + 夜间 | person、car、bicycle 等 | person | Protocol B 源域 / Protocol A 目标域 |

CVC-14 不作为正文主源域，主要原因是其 RGB-T 对齐相对较弱，而本文的 OBRC 模块在训练阶段需要基于同一个 GT 框从 RGB、Thermal 和融合特征中提取对应 RoI。若将弱对齐数据作为主源域，关系图训练会同时受到空间错位和域偏移影响，难以判断方法收益的来源。因此，正文主实验以 LLVIP 和 Aligned-FLIR 作为两个源域，CVC-14 作为困难未知目标域。

### 4.1.2 数据预处理

所有数据集统一为单类别行人检测任务，即

$$
c=\text{person}.
$$

训练和测试前，对三个数据集执行统一预处理：

1. RGB 图像和 Thermal 图像按文件名或官方配对关系组成样本对；
2. 所有标签统一转换为 YOLO/COCO 可评价的 person 类边界框；
3. 边界框裁剪到图像范围内，过滤无效框；
4. 图像输入尺寸统一为 $640\times640$，或与基础检测器官方设置保持一致；
5. 所有方法使用完全相同的训练列表、测试列表和标签转换结果。

Aligned-FLIR 中除 person 之外的 car、bicycle 等已标注类别不作为正类训练，但也不随意转换为 ignore；在 person 检测任务中，它们自然作为非 person 背景出现。CVC-14 的弱对齐作为目标域固有困难处理，本文不声称解决配准问题。

### 4.1.3 实验协议

本文设置两个正文主协议。

| 协议 | 唯一训练源域 | 源域验证/评价 | 未见目标域 1 | 未见目标域 2 | 目标域是否参与调参 | 论文地位 |
|---|---|---|---|---|---:|---|
| Protocol A | LLVIP Train | LLVIP Val/Test | CVC-14 Test | Aligned-FLIR Val/Test | 否 | 正文必做 |
| Protocol B | Aligned-FLIR Train | Aligned-FLIR Val | LLVIP Test | CVC-14 Test | 否 | 正文必做 |

Protocol A 检验模型从低照度固定监控场景向车载场景迁移的能力；Protocol B 检验模型从车载热成像场景向低照度监控场景迁移的能力。两个协议均包含 CVC-14 作为困难目标域，以考察方法面对弱对齐目标数据时的综合鲁棒性。

模型选择规则如下：

$$
\theta^\ast=
\arg\max_{\theta_t}
M_{val}^{source}(\theta_t),
$$

其中 $M_{val}^{source}$ 表示源域验证集指标。目标域测试结果不参与 $\theta^\ast$ 的选择。

### 4.1.4 评价指标

本文主要报告 AP50 和 AP50:95。对两个未知目标域，计算 Target Avg 和 Target Worst：

$$
\operatorname{TargetAvg}
=
\frac{
\operatorname{AP}_{t_1}
+
\operatorname{AP}_{t_2}
}{2},
$$

$$
\operatorname{TargetWorst}
=
\min(
\operatorname{AP}_{t_1},
\operatorname{AP}_{t_2}
).
$$

为了检查泛化收益是否以牺牲源域性能为代价，报告 Source Drop：

$$
\operatorname{SourceDrop}
=
M_{source}^{method}
-
M_{source}^{baseline}.
$$

若使用行人检测原生指标，则报告 log-average miss rate，记作 $MR^{-2}$，该指标越低越好。不同数据集的 MR 设置可能存在过滤规则差异，因此正文中必须说明评价脚本、IoU 阈值、目标高度过滤和遮挡规则。

## 4.2 实验环境与参数

### 4.2.1 实验环境

正文建议使用下表描述硬件和软件环境。具体版本按实际运行环境填写。

| 项目 | 设置 |
|---|---|
| 操作系统 | Windows / Linux，按实际填写 |
| GPU | 待填写，例如 NVIDIA RTX 4090 |
| CPU | 待填写 |
| CUDA | 待填写 |
| Python | 待填写 |
| PyTorch | 待填写 |
| 基础检测器 | ICAFusion |
| 输入尺寸 | $640\times640$ |
| 随机种子 | 至少 3 个，正文可先报告主种子并补充均值方差 |

### 4.2.2 训练参数

所有方法在同一协议内使用相同训练预算，包括输入尺寸、batch size、优化器、epoch 数、预训练权重和评价脚本。推荐初始参数如下。

| 参数 | 设置 |
|---|---|
| 输入尺寸 | $640\times640$ |
| 优化器 | 与基础检测器官方设置一致；若使用 SGD，则初始学习率约 0.01 |
| Weight Decay | $5\times10^{-4}$ |
| Momentum | 0.937，仅在 SGD 设置下使用 |
| 训练 epoch | 100-150 |
| Batch size | 显存允许时尽量 $\geq8$ |
| EMA 系数 $\mu$ | 0.999 |
| 关系损失预热 $t_w$ | 5 epoch |
| 关系损失增长期 $t_r$ | 10 epoch |
| 关系损失最大权重 $\lambda_{max}$ | 0.1 |
| 背景扩展比例 $\kappa$ | 1.5 |
| 背景跨模态边权重 $\eta$ | 0.25 |
| RoIAlign 输出尺寸 | $3\times3$ |
| MCPDA Clean 概率 | 0.25 |

关系损失权重为

$$
\lambda_{rel}(t)=
\begin{cases}
0,&t<t_w,\\
\lambda_{max}\dfrac{t-t_w}{t_r},
&t_w\leq t<t_w+t_r,\\
\lambda_{max},&t\geq t_w+t_r.
\end{cases}
$$

超参数只能基于源域验证集选择。目标域测试结果只在所有设置冻结后报告。

### 4.2.3 对比方法

正文中为了快速形成清晰结论，建议保留以下方法。

| 类别 | 方法 | 作用 |
|---|---|---|
| 单模态下界 | RGB Only、Thermal Only | 判断跨域时哪种模态更可靠 |
| 基础模型 | ICAFusion Source Only | 核心基线 |
| 域泛化对比 | MixStyle | 与特征统计扰动方法比较 |
| 模态鲁棒对比 | Modality Dropout | 判断减少单模态依赖是否足够 |
| 本文拆分 | MCPDA Only | 验证模态感知伪域增强贡献 |
| 本文完整 | OBR-DG | 验证 MCPDA + EMA + OBRC 的整体效果 |

若篇幅允许，可加入 ColorJitter、RandAugment、CrossNorm 和 OA-DG 适配版；若实验资源有限，正文优先保证 Source Only、MixStyle、Modality Dropout、MCPDA Only 和 OBR-DG。

## 4.3 实验分析

本节给出可直接放入正文的实验表格和配图设计。表格中的 “--” 表示待填入真实实验结果，不应提前写成结论。正文最小充分证据链为：主结果、两协议汇总、模块消融、一致性方式对比、复杂度分析。

### 4.3.1 主实验：Protocol A

表 1 用于验证从 LLVIP 源域向 CVC-14 和 Aligned-FLIR 两个未知目标域的泛化能力。若 OBR-DG 在 Target Avg 和 Target Worst 上均优于 Source Only，说明该方法不仅提升平均泛化性能，也改善最困难目标域表现。

| 方法 | 目标域参与训练 | LLVIP AP50 | LLVIP AP50:95 | CVC-14 AP50 | CVC-14 AP50:95 | Aligned-FLIR AP50 | Aligned-FLIR AP50:95 | Target Avg | Target Worst |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RGB Only | 否 | -- | -- | -- | -- | -- | -- | -- | -- |
| Thermal Only | 否 | -- | -- | -- | -- | -- | -- | -- | -- |
| ICAFusion Source Only | 否 | -- | -- | -- | -- | -- | -- | -- | -- |
| MixStyle | 否 | -- | -- | -- | -- | -- | -- | -- | -- |
| Modality Dropout | 否 | -- | -- | -- | -- | -- | -- | -- | -- |
| MCPDA Only | 否 | -- | -- | -- | -- | -- | -- | -- | -- |
| OBR-DG | 否 | -- | -- | -- | -- | -- | -- | -- | -- |

正文分析要点：

1. 比较 OBR-DG 与 ICAFusion Source Only，说明完整方法的总体跨域收益；
2. 比较 MCPDA Only 与 Source Only，说明模态感知伪域增强是否独立有效；
3. 比较 OBR-DG 与 MCPDA Only，说明 OBRC 是否在增强基础上继续贡献；
4. 观察 LLVIP 源域 AP，确认提升不是以明显牺牲源域性能为代价；
5. 观察 Target Worst，确认方法没有只提升较容易目标域。

### 4.3.2 主实验：Protocol B

表 2 用于验证反向泛化能力，即从 Aligned-FLIR 源域向 LLVIP 和 CVC-14 两个未知目标域迁移。该表可以排除方法只适用于 LLVIP 源域或低照度增强的替代解释。

| 方法 | 目标域参与训练 | Aligned-FLIR AP50 | Aligned-FLIR AP50:95 | LLVIP AP50 | LLVIP AP50:95 | CVC-14 AP50 | CVC-14 AP50:95 | Target Avg | Target Worst |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RGB Only | 否 | -- | -- | -- | -- | -- | -- | -- | -- |
| Thermal Only | 否 | -- | -- | -- | -- | -- | -- | -- | -- |
| ICAFusion Source Only | 否 | -- | -- | -- | -- | -- | -- | -- | -- |
| MixStyle | 否 | -- | -- | -- | -- | -- | -- | -- | -- |
| Modality Dropout | 否 | -- | -- | -- | -- | -- | -- | -- | -- |
| MCPDA Only | 否 | -- | -- | -- | -- | -- | -- | -- | -- |
| OBR-DG | 否 | -- | -- | -- | -- | -- | -- | -- | -- |

正文分析要点：

1. 若 Protocol A 和 B 中 OBR-DG 的提升方向一致，可以支持方法具有更一般的跨数据集泛化能力；
2. 若只在 Protocol A 有效而 B 无效，应降低结论强度，说明方法可能依赖 LLVIP 源域特性；
3. CVC-14 在两个协议中均为困难目标域，应重点观察其结果是否下降。

### 4.3.3 双协议汇总

表 3 汇总两个协议中关键方法的目标域 AP50。该表适合放在主结果之后，用一句话给出最清晰的整体结论。

| 方法 | A: CVC AP50 | A: FLIR AP50 | A Target Avg | B: LLVIP AP50 | B: CVC AP50 | B Target Avg | 两协议平均 | 两协议最差 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ICAFusion Source Only | -- | -- | -- | -- | -- | -- | -- | -- |
| MixStyle | -- | -- | -- | -- | -- | -- | -- | -- |
| Modality Dropout | -- | -- | -- | -- | -- | -- | -- | -- |
| MCPDA Only | -- | -- | -- | -- | -- | -- | -- | -- |
| OBR-DG | -- | -- | -- | -- | -- | -- | -- | -- |

建议正文围绕“两协议平均”和“两协议最差”展开分析。如果 OBR-DG 同时提升这两列，可以说明方法不仅改善平均性能，也降低了跨域失败风险。

### 4.3.4 模块消融

表 4 用于证明完整方法中各模块的必要性。该表建议固定在 Protocol A 上完成，能够最快回答 MCPDA、EMA 教师和 OBRC 是否分别有贡献。

| MCPDA | EMA 教师 | 预测一致性 | 目标关系 | 背景关系 | LLVIP AP50 | CVC-14 AP50 | FLIR AP50 | Target Avg |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|  |  |  |  |  | -- | -- | -- | -- |
| ✓ |  |  |  |  | -- | -- | -- | -- |
| ✓ | ✓ | ✓ |  |  | -- | -- | -- | -- |
| ✓ | ✓ |  | ✓ |  | -- | -- | -- | -- |
| ✓ | ✓ |  | ✓ | ✓ | -- | -- | -- | -- |

行含义如下。

| 行 | 方法含义 |
|---:|---|
| 1 | Source Only |
| 2 | MCPDA Only |
| 3 | MCPDA + EMA + Prediction Consistency |
| 4 | MCPDA + EMA + Object Relation |
| 5 | Full OBR-DG |

正文分析要点：

1. 第 2 行优于第 1 行，说明 MCPDA 能改善跨域鲁棒性；
2. 第 4 行优于第 3 行，说明关系一致性比普通预测一致性更有效；
3. 第 5 行优于第 4 行，说明局部背景关系有额外价值；
4. 若第 5 行低于第 4 行，应考虑降低背景边权重或将方法收缩为目标级关系一致性。

### 4.3.5 不同一致性方式对比

表 5 是支撑创新性的关键表。它用于证明性能提升并非来自“任意一致性损失”，而是来自目标-背景跨模态关系建模。

| 一致性方式 | 约束对象 | LLVIP AP50 | CVC-14 AP50 | FLIR AP50 | Target Avg | Source Drop |
|---|---|---:|---:|---:|---:|---:|
| 无一致性 | -- | -- | -- | -- | -- | -- |
| 输出预测一致性 | 分类 + 边界框 | -- | -- | -- | -- | -- |
| 全图特征 L1 | 融合 FPN 特征 | -- | -- | -- | -- | -- |
| RGB-T 直接特征对齐 | RGB/T 分支特征 | -- | -- | -- | -- | -- |
| 全图 Gram 关系 | 整幅图特征关系 | -- | -- | -- | -- | -- |
| 目标跨模态关系 | RGB/T/Fusion 目标节点 | -- | -- | -- | -- | -- |
| 目标-背景关系 | 六节点局部关系图 | -- | -- | -- | -- | -- |

正文分析要点：

1. 输出预测一致性若提升有限，说明 EMA 教师本身不是主要原因；
2. 全图特征 L1 或 RGB-T 直接对齐若低于目标关系，说明直接压缩绝对特征差异可能不适合 RGB-T 域泛化；
3. 全图 Gram 若低于局部关系，说明目标区域和局部背景比整幅图统计更贴合检测任务；
4. 目标-背景关系若最优，支持本文“稳定多模态协作与目标-背景分离关系”的核心假设。

### 4.3.6 复杂度与推理开销

表 6 用于说明 OBR-DG 的训练辅助模块不会增加最终推理模型开销。

| 方法 | 推理参数量 | GFLOPs | FPS | 训练时间/epoch | 峰值显存 |
|---|---:|---:|---:|---:|---:|
| ICAFusion Source Only | -- | -- | -- | -- | -- |
| ICAFusion + MixStyle | -- | -- | -- | -- | -- |
| MCPDA Only | -- | -- | -- | -- | -- |
| OBR-DG 训练状态 | 不适用 | 不适用 | 不适用 | -- | -- |
| OBR-DG 推理模型 | -- | -- | -- | 不适用 | 不适用 |

正文分析要点：

1. OBR-DG 训练阶段需要额外教师前向和关系图计算，因此训练时间和显存会增加；
2. 推理阶段删除教师、MCPDA 和关系模块，因此推理参数量与基础检测器一致；
3. FPS 必须在相同硬件、输入尺寸、batch size、精度模式和预热次数下测量。

### 4.3.7 可放入正文的配图

正文建议使用 4 类图。若篇幅有限，优先保留 Fig. 1、Fig. 2 和 Fig. 4。

| 图号 | 图名 | 内容 | 作用 |
|---|---|---|---|
| Fig. 1 | OBR-DG 总体框架图 | 源域 RGB-T 输入、同步几何、MCPDA、学生、EMA 教师、关系图、联合损失、推理删除辅助模块 | 说明方法整体逻辑 |
| Fig. 2 | MCPDA 模态感知伪域增强示意图 | Clean、RGB Shift、T Shift、Joint Shift 四种策略及 RGB/T 不同增强类型 | 说明非对称模态偏移建模 |
| Fig. 3 | OBRC 六节点关系图 | $o_R,o_T,o_F,b_R,b_T,b_F$ 六节点及三类边：目标跨模态、目标-背景、背景跨模态 | 说明创新模块 |
| Fig. 4 | 目标域检测结果可视化 | Source Only、MixStyle、MCPDA、OBR-DG 在 CVC-14/FLIR/LLVIP 上的检测对比 | 展示定性提升 |
| Fig. 5 | 特征响应图 | RGB、Thermal、Fusion 分支响应热图 | 分析融合是否更关注行人 |
| Fig. 6 | 关系矩阵热图 | 教师干净图、学生伪域图的关系矩阵对比 | 展示关系一致性是否更稳定 |
| Fig. 7 | 关系描述符 t-SNE/UMAP | 绝对特征与关系特征的域分布对比 | 支撑关系更域稳定的机理解释 |

### 4.3.8 正文推荐叙述顺序

实验分析建议按以下顺序写：

1. 先介绍两个单源协议，强调目标域完全不可见；
2. 展示 Protocol A 主结果，说明从 LLVIP 到车载目标域的泛化表现；
3. 展示 Protocol B 主结果，说明反向协议下的泛化表现；
4. 用双协议汇总表给出总体结论；
5. 用模块消融证明 MCPDA 和 OBRC 的独立贡献；
6. 用一致性方式对比证明本文不是简单教师一致性或直接特征对齐；
7. 用复杂度表说明推理无额外开销；
8. 用检测可视化、关系图或响应图补充定性解释。

### 4.3.9 结果讨论模板

当真实结果填入后，可按以下逻辑撰写讨论。

若 OBR-DG 在两个协议上均取得最高 Target Avg：

> Compared with the source-only baseline, OBR-DG consistently improves the average performance on unseen target domains under both protocols. This indicates that learning object-background cross-modal relations under modality-conditioned pseudo-domain shifts can improve the generalization ability of RGB-T pedestrian detectors without accessing target-domain data.

若 OBR-DG 相比 MCPDA Only 继续提升：

> MCPDA improves robustness by exposing the detector to asymmetric modality shifts, while the additional improvement brought by OBRC suggests that stabilizing cross-modal object-background relations provides complementary benefits beyond data augmentation.

若 Prediction Consistency 低于 OBRC：

> The comparison with prediction consistency shows that the improvement cannot be simply attributed to the mean-teacher framework. Directly regularizing outputs is less effective than preserving local relational structures among RGB, thermal, fused object features and their surrounding backgrounds.

若源域性能略有下降但目标域提升：

> Although a slight source-domain performance drop is observed, the target-domain improvement is larger and consistent across unseen domains, suggesting a better trade-off between source discrimination and cross-domain robustness.

若背景关系无明显收益：

> The object-level relation already contributes most of the improvement, while background-related edges show limited or unstable gains. In this case, the final method should emphasize object-level cross-modal relational consistency and treat background modeling as an optional extension.

### 4.3.10 正文最小表图组合

若 SCI 小论文篇幅紧张，建议正文保留以下内容：

| 类型 | 编号 | 内容 |
|---|---|---|
| 表 | 表 1 | Protocol A 主结果 |
| 表 | 表 2 | Protocol B 主结果 |
| 表 | 表 3 | 两协议汇总 |
| 表 | 表 4 | 模块消融 |
| 表 | 表 5 | 一致性方式对比 |
| 表 | 表 6 | 复杂度与推理开销 |
| 图 | Fig. 1 | 总体框架图 |
| 图 | Fig. 2 | OBRC 六节点关系图，或与总体框架合并 |
| 图 | Fig. 3 | 目标域检测可视化 |

这组表图已经能够回答正文最重要的六个问题：方法是否有效、是否双向有效、是否优于基础和常见对比、模块是否有独立贡献、创新约束是否必要、推理是否无额外开销。

