# OBR-DG Method

这是 OBR-DG 论文方法的实验代码框架。最终实验默认使用项目内的 ICAFusion 兼容检测器，并将检测器对比、DG 公平对比、内部消融和进一步分析分开组织。

注意：`icafusion_detector.py` 是满足本项目训练接口的 ICAFusion 兼容实现，不包含第三方官方仓库权重。论文若声称“官方 ICAFusion 复现”，仍需接入并核验官方实现与预训练权重。

## 目录结构

```text
OBR-DG_method/
├── train.py                         # 单次训练入口
├── eval.py                          # 单模型评估入口
├── run_obr_dg.py                    # 兼容入口，等价于 train.py
├── obr_core.py                      # 兼容旧脚本的导入包装层
├── requirements.txt
└── obr_dg/
    ├── config/
    │   └── defaults.py              # ExperimentConfig 与命令行参数
    ├── data/
    │   ├── rgbt_dataset.py          # LLVIP/CVC-14/FLIR RGB-T 数据读取
    │   └── transforms.py            # 同步几何变换与图像张量转换
    ├── models/
    │   ├── icafusion_detector.py    # 最终实验默认 ICAFusion 兼容检测器
    │   ├── tiny_rgbt_detector.py    # 快速验证检测器及模型工厂
    │   └── yolo11_rgbt_detector.py  # 保留的检测器迁移实现，不用于确定版主实验
    ├── methods/
    │   ├── augmix.py                # AugMix 外观增强与 JSD 一致性
    │   ├── mcpda.py                 # 模态感知伪域增强
    │   ├── ema.py                   # EMA 教师更新
    │   └── obrc.py                  # 目标-背景跨模态关系一致性
    ├── losses/
    │   ├── detection_loss.py        # 检测损失
    │   └── consistency_losses.py    # 预测/特征/Gram 一致性对照
    ├── engine/
    │   ├── trainer.py               # 训练主循环
    │   └── evaluator.py             # AP 评估
    ├── experiments/
    │   ├── 30_final_comparisons.py  # Table 1-6
    │   ├── 31_final_ablations.py    # Table 7-10
    │   ├── 32_final_analysis.py     # Table 11-14
    │   └── final_design.py          # 确定版协议与表格公共定义
    └── utils/
        ├── boxes.py                 # IoU、NMS、框格式转换
        ├── io.py                    # JSON/CSV 输出
        └── seed.py                  # 随机种子
```

## 数据集约定

默认数据根目录：

```text
E:\OBR-DG\dataset
```

当前代码会自动识别以下目录：

```text
LLVIP\LLVIP\visible\train
LLVIP\LLVIP\infrared\train
LLVIP\LLVIP\labels\train

CVC-14\CVC-14\visible\train
CVC-14\CVC-14\infrared\train
CVC-14\CVC-14\labels\train

FLIR-align-3class\FLIR-align-3class\visible\train
FLIR-align-3class\FLIR-align-3class\infrared\train
FLIR-align-3class\FLIR-align-3class\labels\train
```

标签默认读取 YOLO 格式：

```text
class cx cy w h
```

其中只使用 `class=0` 作为 person。

## 快速调试

```powershell
E:\Project\environment\Scripts\python.exe E:\OBR-DG\code\OBR-DG_method\train.py --dataset-root E:\OBR-DG\dataset --output-root E:\OBR-DG\process\results_debug --method obr_dg --source llvip --targets cvc,flir --epochs 1 --batch-size 1 --image-size 128 --max-train-samples 8 --max-eval-samples 8 --workers 0 --device cpu
```

## 正式训练示例

Protocol A，LLVIP 作为唯一源域：

```powershell
E:\Project\environment\Scripts\python.exe E:\OBR-DG\code\OBR-DG_method\train.py --dataset-root E:\OBR-DG\dataset --output-root E:\OBR-DG\process\results --detector icafusion --method obr_dg --source llvip --targets cvc,flir --epochs 100 --batch-size 4 --image-size 416 --device cuda
```

Protocol B，Aligned-FLIR 作为唯一源域：

```powershell
E:\Project\environment\Scripts\python.exe E:\OBR-DG\code\OBR-DG_method\train.py --dataset-root E:\OBR-DG\dataset --output-root E:\OBR-DG\process\results --detector icafusion --method obr_dg --source flir --targets llvip,cvc --epochs 100 --batch-size 4 --image-size 416 --device cuda
```

## 方法名称

- `rgb_only`
- `thermal_only`
- `source_only`
- `augmix`
- `mixstyle`
- `modality_dropout`
- `mcpda`
- `mcpda_rgb_only`
- `mcpda_thermal_only`
- `mcpda_shared`
- `prediction_consistency`
- `feature_l1`
- `direct_rgbt`
- `full_gram`
- `object_relation`
- `relation_rgb_t_object`
- `relation_rgb_t_f_object`
- `relation_object_background`
- `obr_dg_no_ema`
- `obr_dg_no_object`
- `obr_dg_no_background`
- `obr_dg`

## 确定版实验结构

| 表格 | 内容 | 执行入口 |
|---|---|---|
| 1-6 | 协议、RGB-T 检测器比较、DG 方法公平比较 | `30_final_comparisons.py` |
| 7-10 | MCPDA、总体组件、一致性、关系图消融 | `31_final_ablations.py` |
| 11-14 | Day/Night、尺度、三种子、复杂度 | `32_final_analysis.py` |

完整命令见仓库根目录 `FINAL_EXPERIMENT_COMMANDS.md`。输出统一位于 `obr_dg/runs/final_design`。

外部方法 C2Former、TFDet、E2E-MFD、M-SpecGene、SWAD、OA-DG、Single-DGOD、DivAlign 不会由统一训练器伪装复现；它们通过 `code/other_method/<method>/results.csv` 导入同协议结果。

## 旧版扩展实验

实验编号 17 保留给已有的最终结果修复流程；新增实验从 18 开始：

| 编号 | 脚本 | 用途 | 主要输出目录 |
|---|---|---|---|
| 18 | `18_public_dg_baselines.py` | 公共 DG/鲁棒性基线 | `obr_dg/runs/18_log` |
| 19 | `19_rgbt_external_comparison.py` | RGB-T 外部方法同划分对比 | `obr_dg/runs/19_log` |
| 20 | `20_detector_transfer.py` | 跨检测器迁移验证 | `obr_dg/runs/20_log` |
| 21 | `21_statistical_significance.py` | 置信区间、效应量与显著性 | `obr_dg/runs/21_log` |
| 22 | `22_interaction_ablation.py` | 模块交互与细粒度消融 | `obr_dg/runs/22_log` |
| 23 | `23_modality_robustness.py` | 模态噪声、缺失与错位鲁棒性 | `obr_dg/runs/23_log` |
| 24 | `24_subgroup_error_analysis.py` | 尺度/场景子组与 FP/FN 分析 | `obr_dg/runs/24_log` |
| 25 | `25_extended_complexity.py` | 参数量、GFLOPs、FPS、显存与训练时间 | `obr_dg/runs/25_log` |

完整运行命令见 `V4_EXPERIMENT_COMMANDS.md`。外部方法来源与结果模板见 `../other_method/METHOD_SOURCES.md`。

## 替换为官方 ICAFusion

接入官方 ICAFusion 时，替换 `obr_dg/models/icafusion_detector.py`，并保持 forward 返回：

```python
pred, features = model(rgb, tir)
features = {"rgb": F_R, "tir": F_T, "fused": F_F}
```

这样 `MCPDA`、`EMA`、`OBRC`、训练器和评估器都可以继续复用。
