# OBR-DG Full V4

V4 以 V3（18eea6c）为基础。网络、P2/P3/P4 关系图、配对裁剪和推理流程沿用 V3。训练参数集中在 [full_v4.py](obr_dg/full_v4.py)，仅对完整方法生效。以下参数为待验证的设计值。

| 训练项 | V4 设置 |
|---|---|
| 小目标尺度 | 宽高按输入图像归一化，s = clip((0.08 − √(wh)) / 0.045, 0, 1) |
| P3 回归 | 对匹配框按 1 + 0.40s 加权取平均，再乘以 1 + 0.08 × mean(s)。即使所有匹配框同样小，也能保留最多 8% 的整体增益 |
| P3 目标置信度 | 从非负 CIoU 向 IoU 插值，比例为 0.25s。没有重叠的预测仍为零分 |
| 重复匹配 | 各检测层分别按图像、锚框和网格位置保留最高置信度监督值，回归仍使用全部匹配 |
| 关系损失 | 先按 V3 的尺度规则混合各层，再按 1 + 0.20s 对有效行人加权取平均 |

运行时 run_settings.json 记录版本和参数。评估文件新增 F1（%），与精确率和召回率一样取自该次评估的最大 F1 点。比较固定阈值下的漏检率需另行统计。模型仍按源域验证集 AP50 选取。

本目录包含 OBR-DG 正式版本的全部运行代码：

- `obr_dg/modules/mcpda.py`：模态条件伪域增强；
- `obr_dg/modules/ema_teacher.py`：EMA 教师特征提取和一致性权重调度；
- `obr_dg/modules/obrc.py`：按目标尺寸组合 P2、P3 和 P4 的目标与背景关系。
- `obr_dg/modules/pedestrian.py`：配对裁剪、曝光校正与背景掩码。
- `obr_dg/modules/baselines.py`：AugMix/MixStyle 对照实现，不属于本文创新；
- `obr_dg/formal`：固定协议、审计、交叉验证、正式训练调度和官方评估；
- `third_party/ICAFusion`：固定提交的官方 ICAFusion 代码及 OBR-DG 接入补丁；
- `weights/README.md`：预训练权重获取和校验说明。

正式 OBR-DG 由 MCPDA 与 OBRC 组成。训练期使用 EMA teacher、GT 引导的对象/局部背景节点和关系一致性损失；推理期只保留 ICAFusion student detector。

## 三项核心模块如何连接

```text
源域 RGB-T 图像
      │
      ├── clean view ───────────────→ EMA Teacher
      │                                  │
      └── MCPDA pseudo-domain view → Student ICAFusion
                                         │
                P2 (RGB/T) + P3/P4 (RGB/T/Fused)
                                         │
                              OBRC 多尺度关系图
                                         │
                        student–teacher relation loss
```

`third_party/ICAFusion/obr_dg_bridge.py` 只是适配器。它实际导入
`obr_dg.modules`，因此正式训练执行的是上述第一方模块，而不是第三方目录中的隐藏副本。

## 12 轮协议 A 对比

从本目录运行下列命令。这个短实验保留正式版的数据划分、输入尺寸、随机种子、选模规则与评估器。正式训练入口仍为 100 轮。

```powershell
E:\Project\pcnet-py310\python.exe -u -m obr_dg.formal.run_pilot12 --protocol A --method obr_dg --device 0 --batch-size 4 --workers 2 --output-root E:\OBR-DG\full_v4
```

输出位于 `pilot12/protocol_a/obr_dg_seed100/`。其中 `run_settings.json` 记录本次训练轮数、权重摘要和划分摘要。目录已有结果时需另选输出根目录。`source_scales.csv` 记录源域配对裁剪前后的两组行人数量。小行人组使用归一化框面积平方根小于 0.08 的内部训练阈值。该统计不能代替测试集的小目标 AP。

12 轮训练中，关系损失在前 3 轮关闭，第 4 到第 7 轮线性增加，最后一轮关闭额外配对裁剪。对照时应分别核对各目标域的 AP50 和 AP50:95，目标域结果不参与选模。

## 100 轮正式训练

固定值定义在 `obr_dg/formal/__init__.py`：

```python
FORMAL_SEED = 100
FORMAL_EPOCHS = 100
FORMAL_IMAGE_SIZE = 640
```

从本目录运行：

```powershell
E:\Project\pcnet-py310\python.exe -u -m obr_dg.formal.run_formal --protocol A --method obr_dg --device 0 --batch-size 4 --workers 2 --output-root E:\OBR-DG\formal_results_full_v4
```

正式模型结构来自 ICAFusion 上游提交 `6c06b831c70f484b7a434d51cd71e2a2586d1998`。详细来源记录见 `third_party/ICAFusion/UPSTREAM_COMMIT.txt`，第三方许可见 `third_party/ICAFusion/LICENSE`。

