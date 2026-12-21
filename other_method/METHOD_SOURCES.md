# 方法来源与源码地址

更新时间：2026-09-19。

| 目录 | 方法 | 类型 | 论文/方法来源 | GitHub 源码 | 本项目状态 |
|---|---|---|---|---|---|
| `augmix` | AugMix | 图像鲁棒性/DG | ICLR 2020, AugMix | https://github.com/google-research/augmix | 已统一接入 |
| `mixstyle` | MixStyle | 域泛化 | ICLR 2021, Domain Generalization with MixStyle | https://github.com/KaiyangZhou/mixstyle-release | 已统一接入 |
| `modality_dropout` | Modality Dropout | 多模态正则化 | 通用模态缺失基线 | 无唯一官方仓库 | 已统一接入 |
| `feature_l1` | Feature L1 | 内部对照 | 本文定义的全图特征 L1 对齐 | 不适用 | 已统一接入 |
| `swad` | SWAD | 域泛化 | NeurIPS 2021, SWAD | https://github.com/khanrc/swad | 待检测适配/待填 |
| `l2a_ot` | L2A-OT | 域泛化 | ECCV 2020, Learning to Generate Novel Domains for Domain Generalization | 未核实到官方独立仓库 | 待复现/待填 |
| `single_dgod` | Single-DGOD | 单域泛化检测 | Cyclic-Disentangled Self-Distillation | https://github.com/AmingWu/Single-DGOD | 待同划分复现/待填 |
| `divalign` | DivAlign | 单域泛化检测 | CVPR 2024, Diversification and Alignment | https://github.com/msohaildanish/DivAlign | 待同划分复现/待填 |
| `baanet` | BAANet | RGB-T 检测 | BAANet 论文 | 未核实到官方仓库 | 待复现/待填 |
| `c2former` | C2Former | RGB-IR 检测 | IEEE TGRS 2024, C2Former | https://github.com/yuanmaoxun/C2Former | 待同划分复现/待填 |
| `daff` | DaFF | RGB-T 检测 | DaFF 论文 | 未核实到官方仓库 | 待复现/待填 |
| `tfdet` | TFDet | RGB-T 行人检测 | Target-aware Fusion for RGB-T Pedestrian Detection | https://github.com/XueZ-phd/TFDet | 待同划分复现/待填 |
| `mmpedet` | MMPeDet | RGB-T 检测 | MMPeDet 论文 | 未核实到官方仓库 | 待复现/待填 |
| `e2e_mfd` | E2E-MFD | RGB-T 检测 | E2E-MFD 系列 | https://github.com/icey-zhang/E2E-MFD-HOD | 待同划分复现/待填 |
| `m_specgene` | M-SpecGene | 多光谱检测 | M-SpecGene | https://github.com/CalayZhou/M-SpecGene | 待同划分复现/待填 |

## 使用原则

1. “官方源码未核实”表示截至更新时间没有找到可确认的作者公开仓库，不等同于方法不存在。
2. 禁止把第三方仓库标成官方源码；采用第三方复现时必须在论文实验设置中注明仓库、提交号和改动。
3. SWAD、L2A-OT 等分类域泛化方法迁移到检测任务时，必须说明模型选择、检测损失和训练预算的适配。
4. RGB-T 外部方法必须在 LLVIP/CVC-14/Aligned-FLIR 的本文 Protocol A/B 上重新训练和评价。
5. 建议记录 Git 提交号、环境文件、随机种子、显卡、训练时长、参数量和 GFLOPs，满足可复现性审稿要求。
