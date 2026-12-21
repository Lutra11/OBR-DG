# Experiment Index

所有实验均固定 seed=100、epochs=100、image size=640。每个目录中的 `run.ps1` 都会调用同一个正式训练入口；训练前入口会自动重新生成协议并执行审计。

| 编号 | 类别 | 协议 | 方法 | 说明 |
|---|---|---|---|---|
| E1 | 主实验/基线 | A | `source_only` | 正式源域基线：LLVIP 训练，CVC-14 / Aligned-FLIR 测试。 |
| E2 | 主实验/基线 | A | `obr_dg` | 正式主方法：LLVIP 训练，CVC-14 / Aligned-FLIR 测试。 |
| E3 | 主实验/基线 | B | `source_only` | 正式源域基线：Aligned-FLIR 训练，LLVIP / CVC-14 测试。 |
| E4 | 主实验/基线 | B | `obr_dg` | 正式主方法：Aligned-FLIR 训练，LLVIP / CVC-14 测试。 |
| E5 | 主实验/基线 | A | `augmix` | 统一 ICAFusion 检测器上的 AugMix 基线。 |
| E6 | 主实验/基线 | B | `augmix` | 统一 ICAFusion 检测器上的 AugMix 基线。 |
| E7 | 主实验/基线 | A | `mixstyle` | 统一 ICAFusion 检测器上的 MixStyle 基线。 |
| E8 | 主实验/基线 | B | `mixstyle` | 统一 ICAFusion 检测器上的 MixStyle 基线。 |
| E9 | 内部验证 | A | `mcpda` | MCPDA 独立贡献实验。 |
| E10 | 内部验证 | B | `mcpda` | MCPDA 在 Protocol B 的验证实验。 |
| E11 | 内部验证 | A | `object_relation` | 对象关系一致性实验。 |
| E12 | 内部验证 | B | `object_relation` | 对象关系一致性在 Protocol B 的验证实验。 |

主结果表只汇总外部方法、Source Only、AugMix、MixStyle 和 OBR-DG。E9–E12 属于内部机制验证，不应作为“与自己比较”的主实验行。

尚未接入官方代码的外部方法不在本目录中创建空壳实验。

