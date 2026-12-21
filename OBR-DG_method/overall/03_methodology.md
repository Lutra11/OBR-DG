# 3 方法论

本章面向单源 RGB-T 行人检测域泛化任务，给出问题建模、基础约束以及本文 OBR-DG 方法的整体算法设计。本文的核心思想是：在训练阶段完全不访问目标域数据的前提下，通过模态感知伪域增强模拟 RGB 与热红外传感器的非对称域偏移，并利用干净样本上的 EMA 教师网络约束伪域学生网络中的目标-背景跨模态关系，使检测器在未知数据集上保持更稳定的多模态协作结构。

## 3.1 问题建模

### 3.1.1 应用场景与任务定义

RGB-T 行人检测旨在同时利用可见光图像和热红外图像完成行人定位。与单模态检测相比，RGB-T 检测能够在光照不足、阴影遮挡、热目标突出或背景干扰明显的场景中获得更互补的感知信息。然而，在实际部署中，训练集和测试场景往往来自不同摄像机、不同采集平台和不同环境条件，导致模型在源数据集上学习到的外观分布和模态协作方式难以直接迁移到未知数据集。

本文研究严格的单源域泛化设置。设唯一可见源域为

$$
\mathcal D_s=
\{(x_i^R,x_i^T,y_i)\}_{i=1}^{N_s},
$$

其中 $x_i^R$ 表示第 $i$ 个样本的 RGB 图像，$x_i^T$ 表示与之配对的热红外图像，$y_i$ 为行人检测标注。检测器记为

$$
f_\theta:(x^R,x^T)\rightarrow P,
$$

其中 $\theta$ 为模型参数，$P$ 为检测预测结果，包括目标类别置信度和边界框位置。

训练阶段只允许使用 $\mathcal D_s$ 更新模型参数。训练完成后，模型需要直接在多个未知目标域

$$
\mathcal D_t^{(1)},\mathcal D_t^{(2)},\ldots,\mathcal D_t^{(K)}
$$

上测试。目标域数据在训练和模型选择阶段均不可见。本文的优化目标可概括为：在保持源域检测性能的同时，提高模型在未知目标域上的平均性能和最差域性能，即

$$
\max_\theta\ 
\frac{1}{K}\sum_{k=1}^{K}
\operatorname{AP}\left(f_\theta,\mathcal D_t^{(k)}\right),
$$

同时避免某一个目标域性能显著下降。实际实验中使用 Target Avg 和 Target Worst 衡量跨域泛化能力：

$$
\operatorname{TargetAvg}
=
\frac{1}{K}\sum_{k=1}^{K}
M_t^{(k)},
$$

$$
\operatorname{TargetWorst}
=
\min_{k} M_t^{(k)},
$$

其中 $M_t^{(k)}$ 表示第 $k$ 个目标域上的评价指标，本文主要使用 AP50 和 AP50:95。

### 3.1.2 单源域泛化约束

为了区别于无监督域适应和多源域泛化，本文采用以下约束。

| 约束 | 具体要求 |
|---|---|
| 单源训练 | 每次实验只使用一个数据集的训练集作为源域 |
| 目标域不可见 | 训练阶段不使用任何目标域图像、标签或无标签统计量 |
| 不做目标域适应 | 不在目标域上微调、伪标签训练或测试时更新参数 |
| 不用目标域调参 | 损失权重、增强强度、最佳 epoch 只能根据源域验证集选择 |
| 统一评价 | 所有方法使用相同标签转换、输入尺寸、训练预算和评价脚本 |

该设置更接近真实部署场景：模型在已知源数据集上训练完成后，需要直接迁移到新的摄像机或新的采集环境，而无法提前获得目标场景数据。

### 3.1.3 RGB-T 跨数据集泛化困难

RGB-T 行人检测的跨数据集泛化困难主要来自三个方面。

第一，RGB 外观偏移明显。不同数据集可能具有不同光照、曝光、白平衡、成像噪声、模糊程度和背景纹理。例如，固定监控场景与车载场景之间不仅视角不同，背景结构和目标尺度分布也显著不同。

第二，热红外模态具有独立的传感器偏移。热红外图像的灰度响应、动态范围、热噪声、条纹噪声和局部饱和等变化与 RGB 外观变化并不同步。因此，将相同增强参数同时施加到 RGB 和 Thermal 上，难以模拟真实的非对称传感器变化。

第三，跨模态融合关系可能失稳。RGB-T 检测器在源域中可能学到偶然成立的模态相关性，例如某类背景在 RGB 和 Thermal 中同时出现，或某个源域中 Thermal 始终比 RGB 更可靠。当模型迁移到目标域后，这种固定协作模式可能导致融合特征错误放大背景或抑制有效模态。

因此，本文不直接追求缩小源域与目标域的统计距离，因为目标域在训练阶段不可见；也不直接强制 RGB 和 Thermal 特征相同，因为两种模态具有互补性和差异性。本文关注的是：在不访问目标域的条件下，能否通过源域内构造的伪域变化，使模型学习到更稳定的跨模态目标-背景关系。

## 3.2 算法设计

### 3.2.1 总体框架

本文提出 Object-Background Relational Domain Generalization，简称 OBR-DG。训练框架由四个部分组成：

1. RGB-T 基础检测器；
2. MCPDA 模态感知伪域增强；
3. 干净教师-伪域学生训练框架；
4. OBRC 目标-背景跨模态关系一致性约束。

设基础检测器输出为

$$
(P,F_R,F_T,F_F)=f_\theta(x^R,x^T),
$$

其中 $P$ 为检测预测，$F_R$、$F_T$ 和 $F_F$ 分别表示 RGB 分支、Thermal 分支和融合分支的特征。对于包含 FPN 结构的检测器，可进一步记为

$$
F_m=\{F_m^l\}_{l\in\mathcal L},\quad m\in\{R,T,F\},
$$

其中 $\mathcal L$ 表示候选特征层集合，例如 P3、P4 和 P5。

训练时，源域样本首先经过同步几何变换，得到干净图像对和对应标签；随后 MCPDA 对 RGB 与 Thermal 执行独立外观扰动，生成伪域图像。学生网络处理伪域图像，教师网络处理干净图像。二者使用相同几何坐标下的 GT 框提取目标和局部背景特征，并构建关系矩阵。最终通过检测损失和关系一致性损失共同优化学生网络。

推理时只保留学生检测器，删除 MCPDA、EMA 教师、RoI 关系提取和关系损失。因此 OBR-DG 不增加最终推理阶段的理论参数量和计算量。

### 3.2.2 基础检测器与特征接口

本文以 RGB-T 检测器作为基础网络。为了明确性能提升来自域泛化设计，而不是检测头结构改变，本文保留基础检测器的检测头和原始检测损失，仅在训练阶段读取中间特征用于关系建模。

在第 $l$ 个特征层，RGB、Thermal 和融合特征分别为

$$
F_R^l\in\mathbb R^{C_R^l\times H_l\times W_l},
\quad
F_T^l\in\mathbb R^{C_T^l\times H_l\times W_l},
\quad
F_F^l\in\mathbb R^{C_F^l\times H_l\times W_l}.
$$

若三类特征通道数不同，使用轻量线性投影统一维度：

$$
\tilde F_m^l=\phi_m^l(F_m^l),\quad m\in\{R,T,F\},
$$

其中 $\phi_m^l$ 为 $1\times1$ 卷积或线性投影。投影层仅用于关系计算中的维度匹配，不改变基础检测头。为避免投影头本身解释全部增益，实验中应比较无投影、线性投影和两层 MLP 投影。

### 3.2.3 MCPDA：模态感知伪域增强

MCPDA 的目标是在源域内部构造外观变化，使模型接触到更多潜在域偏移形式。与普通增强不同，MCPDA 区分几何变换和外观变换：几何变换必须在 RGB、Thermal 和 GT 之间同步，外观扰动则按模态独立采样。

首先执行同步几何变换：

$$
(x_c^R,x_c^T,y_c)=
\mathcal A_{geo}(x^R,x^T,y).
$$

其中 $\mathcal A_{geo}$ 包括 resize、letterbox、水平翻转以及能够正确更新边界框的裁剪操作。同步几何变换保证两种模态和 GT 框仍处于同一空间坐标系。

随后对两种模态分别执行外观扰动：

$$
x_a^R=\mathcal A_R(x_c^R;\xi_R),
\qquad
x_a^T=\mathcal A_T(x_c^T;\xi_T),
$$

其中 $\xi_R$ 和 $\xi_T$ 独立采样。RGB 增强主要模拟亮度、曝光、色彩、模糊和压缩变化；Thermal 增强主要模拟灰度响应、动态范围、热噪声、条纹噪声和坏点。

每个样本从四种策略中采样：

| 策略 | RGB | Thermal | 作用 |
|---|---|---|---|
| Clean | 不变 | 不变 | 保留源域判别能力和稳定参照 |
| RGB Shift | 扰动 | 不变 | 模拟可见光单模态偏移 |
| T Shift | 不变 | 扰动 | 模拟热红外单模态偏移 |
| Joint Shift | 独立扰动 | 独立扰动 | 模拟两种模态同时但不同方式变化 |

初始采样概率设为

$$
p_{clean}=p_R=p_T=p_{joint}=0.25.
$$

MCPDA 不使用任何目标域统计量，也不试图生成特定目标域风格。它只提供一种训练期扰动机制，用来提升模型对非对称模态变化的适应能力。

### 3.2.4 EMA 教师-学生关系参照

为了避免直接将伪域学生特征与同一步学生自身特征对齐，本文引入 EMA 教师网络。学生网络处理伪域样本：

$$
(P_s,F_{R,s},F_{T,s},F_{F,s})
=f_\theta(x_a^R,x_a^T).
$$

教师网络处理对应的干净样本：

$$
(P_t,F_{R,t},F_{T,t},F_{F,t})
=f_{\bar\theta}(x_c^R,x_c^T).
$$

教师参数由学生参数的指数滑动平均更新：

$$
\bar\theta\leftarrow
\mu\bar\theta+(1-\mu)\theta,
$$

其中 $\mu$ 为 EMA 系数，初始设置为 $0.999$。教师分支不参与反向传播：

$$
\nabla_{\bar\theta}L_{rel}=0.
$$

由于教师输入为干净图像，且参数由历史学生模型平滑得到，教师分支可以提供相对稳定的关系结构参照。本文不使用教师伪标签，因为源域训练样本已有 GT 框；使用真实框进行区域提取可以减少伪框误差对关系学习的干扰。

### 3.2.5 OBRC：目标-背景跨模态关系一致性

OBRC 是本文的核心创新模块。其基本思想不是强制 RGB、Thermal 和融合特征数值相同，而是约束同一目标周围多模态节点之间的相对关系在干净域和伪域之间保持稳定。

对于第 $i$ 个 GT 框 $b_i=(x_i,y_i,w_i,h_i)$，从第 $l$ 个特征层提取目标区域特征：

$$
o_{R,i}^l=
\operatorname{GAP}
\left(\operatorname{RoIAlign}(F_R^l,b_i)\right),
$$

$$
o_{T,i}^l=
\operatorname{GAP}
\left(\operatorname{RoIAlign}(F_T^l,b_i)\right),
$$

$$
o_{F,i}^l=
\operatorname{GAP}
\left(\operatorname{RoIAlign}(F_F^l,b_i)\right).
$$

为了适应不同目标尺度，可根据目标面积自适应选择 FPN 层：

$$
l_i=
\operatorname{clip}
\left(
l_0+
\left\lfloor
\log_2
\frac{\sqrt{w_ih_i}}{s_0}
\right\rfloor
\right).
$$

其中 $s_0$ 为参考尺度，$l_0$ 为参考层级。小目标倾向于使用高分辨率层，大目标倾向于使用低分辨率层。

除目标区域外，本文进一步构造局部背景环。将目标框按比例 $\kappa$ 扩大：

$$
b_i^+=\operatorname{Expand}(b_i,\kappa).
$$

局部背景区域定义为扩展框减去原目标框：

$$
\mathcal R_i=b_i^+\setminus b_i.
$$

为避免相邻行人污染背景区域，进一步从背景环中移除其他 GT 框：

$$
\mathcal R_i=
(b_i^+\setminus b_i)
\setminus
\bigcup_{j\ne i}b_j.
$$

三种模态上的背景特征为

$$
b_{R,i}^l=
\operatorname{MaskPool}(F_R^l,\mathcal R_i),
$$

$$
b_{T,i}^l=
\operatorname{MaskPool}(F_T^l,\mathcal R_i),
$$

$$
b_{F,i}^l=
\operatorname{MaskPool}(F_F^l,\mathcal R_i).
$$

对于每个目标，构造六节点集合：

$$
\mathcal V_i=
\{
o_{R,i},o_{T,i},o_{F,i},
b_{R,i},b_{T,i},b_{F,i}
\}.
$$

每个节点先进行归一化：

$$
\hat z=
\frac{\operatorname{LN}(z)}
{\|\operatorname{LN}(z)\|_2+\epsilon}.
$$

将六个节点组成矩阵：

$$
Z_i=
[
\hat o_{R,i},
\hat o_{T,i},
\hat o_{F,i},
\hat b_{R,i},
\hat b_{T,i},
\hat b_{F,i}
].
$$

关系矩阵定义为

$$
G_i=Z_iZ_i^\top\in\mathbb R^{6\times6}.
$$

其中 $G_i(p,q)$ 表示第 $p$ 个节点与第 $q$ 个节点之间的余弦相似度。对角线元素不参与损失，矩阵对称，因此实际计算时只统计有效非对角边。

本文关注三类关系边。目标跨模态边为

$$
\mathcal E_{obj}=
\{(o_R,o_T),(o_R,o_F),(o_T,o_F)\},
$$

用于刻画 RGB、Thermal 和融合特征如何共同表示同一个行人。目标-背景边为

$$
\mathcal E_{ob}=
\{(o_R,b_R),(o_T,b_T),(o_F,b_F)\},
$$

用于刻画每种模态内部目标与局部背景的分离关系。背景跨模态边为

$$
\mathcal E_{bg}=
\{(b_R,b_T),(b_R,b_F),(b_T,b_F)\},
$$

用于描述背景在不同模态中的对应关系。由于背景本身跨域变化较大，背景跨模态边使用较小权重 $\eta$。边权矩阵为

$$
W_{pq}=
\begin{cases}
1,&(p,q)\in\mathcal E_{obj}\cup\mathcal E_{ob},\\
\eta,&(p,q)\in\mathcal E_{bg},\\
0,&\text{otherwise}.
\end{cases}
$$

学生和教师分别得到关系矩阵 $G_{i,stu}$ 与 $G_{i,tea}$。关系一致性损失定义为

$$
L_{rel}=
\frac{1}{\sum_i w_i+\epsilon}
\sum_{i=1}^{N_o}
w_i
\rho
\left(
W\odot
\left[
G_{i,stu}
-
\operatorname{sg}(G_{i,tea})
\right]
\right),
$$

其中 $N_o$ 为当前 batch 中有效目标数量，$w_i$ 为目标权重，首版取 $w_i=1$；$\rho(\cdot)$ 为 Smooth L1 或 Huber 损失；$\operatorname{sg}(\cdot)$ 表示停止梯度；$\odot$ 表示逐元素乘法。

### 3.2.6 联合优化目标

检测损失沿用基础检测器的原始定义：

$$
L_{det}=L_{cls}+\lambda_{box}L_{box}+\lambda_{obj}L_{obj}.
$$

总损失为

$$
L_{total}=
L_{det}
+
\lambda_{rel}(t)L_{rel}.
$$

为避免训练初期特征不稳定导致错误关系约束，关系损失采用预热和线性增长：

$$
\lambda_{rel}(t)=
\begin{cases}
0,&t<t_w,\\
\lambda_{max}\dfrac{t-t_w}{t_r},
&t_w\leq t<t_w+t_r,\\
\lambda_{max},&t\geq t_w+t_r.
\end{cases}
$$

其中 $t_w$ 为预热 epoch，$t_r$ 为增长 epoch，$\lambda_{max}$ 为最大关系损失权重。初始设置可取 $t_w=5$、$t_r=10$、$\lambda_{max}=0.1$。

### 3.2.7 训练与推理流程

训练阶段每个 batch 的流程如下。

```text
Input: source RGB-T pair (x^R, x^T), ground truth y

1. Apply shared geometry:
   (x_c^R, x_c^T, y_c) = A_geo(x^R, x^T, y)

2. Sample MCPDA policy:
   x_a^R = A_R(x_c^R; xi_R)
   x_a^T = A_T(x_c^T; xi_T)

3. Student forward:
   (P_s, F_s) = f_theta(x_a^R, x_a^T)

4. Teacher forward without gradient:
   (P_t, F_t) = f_bar_theta(x_c^R, x_c^T)

5. Compute detection loss:
   L_det = detection_loss(P_s, y_c)

6. Build object-background relation graphs:
   G_s = build_graph(F_s, y_c)
   G_t = build_graph(F_t, y_c)

7. Compute total loss:
   L_total = L_det + lambda_rel(t) * L_rel(G_s, sg(G_t))

8. Update student parameters by back-propagation.

9. Update teacher parameters by EMA.
```

推理阶段只使用训练好的学生检测器：

$$
P=f_\theta(x^R,x^T).
$$

因此，OBR-DG 的训练辅助模块不会改变最终部署模型结构。这一点需要在复杂度实验中报告参数量、GFLOPs 和 FPS 进行验证。

