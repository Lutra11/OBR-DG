# 外部结果 CSV 格式

每个外部方法目录中的 `results.csv` 预置 Protocol A/B 各一行。将“待填”替换为实际结果后，实验 18/19/20 会自动读取。

| 字段 | 含义 |
|---|---|
| `method` | 方法目录名 |
| `detector` | 检测器/骨干名称 |
| `source` | `LLVIP` 或 `FLIR-align-3class` |
| `seed` | 随机种子 |
| `same_split` | 是否严格使用本文划分，填 `yes`/`no` |
| `source_AP50`、`source_AP50:95` | 源域测试指标 |
| `<dataset>_AP50`、`<dataset>_AP50:95` | 各目标域指标 |
| `Target Avg`、`Target Worst` | 当前协议目标域均值和最差值 |
| `params_m`、`gflops` | 参数量/M 和计算量/GFLOPs |
| `train_seconds` | 完整训练耗时/秒 |

每个随机种子应占一行。正式表格建议至少使用 `42,43,44` 三个种子，不要只填论文公开的单次结果。
