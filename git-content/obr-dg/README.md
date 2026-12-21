# OBR-DG Formal Method

本目录包含 OBR-DG 正式版本的全部运行代码：

- `obr_dg/modules/mcpda.py`：模态条件伪域增强；
- `obr_dg/modules/ema_teacher.py`：EMA 教师特征提取和一致性权重调度；
- `obr_dg/modules/obrc.py`：六节点对象–背景关系图与一致性损失；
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
                  RGB / Thermal / Fused P3 features
                                         │
                              OBRC 六节点关系图
                                         │
                        student–teacher relation loss
```

`third_party/ICAFusion/obr_dg_bridge.py` 只是适配器。它实际导入
`obr_dg.modules`，因此正式训练执行的是上述第一方模块，而不是第三方目录中的隐藏副本。

固定值定义在 `obr_dg/formal/__init__.py`：

```python
FORMAL_SEED = 100
FORMAL_EPOCHS = 100
FORMAL_IMAGE_SIZE = 640
```

从本目录运行：

```powershell
E:\Project\pcnet-py310\python.exe -u -m obr_dg.formal.run_formal --protocol A --method obr_dg --device 0 --batch-size 4 --workers 2
```

正式模型结构来自 ICAFusion 上游提交 `6c06b831c70f484b7a434d51cd71e2a2586d1998`。详细来源记录见 `third_party/ICAFusion/UPSTREAM_COMMIT.txt`，第三方许可见 `third_party/ICAFusion/LICENSE`。

