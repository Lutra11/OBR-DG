# AugMix

- 状态：已接入本项目统一训练器，可直接运行 `run.py`。
- 原论文：AugMix: A Simple Data Processing Method to Improve Robustness and Uncertainty。
- 官方源码：https://github.com/google-research/augmix
- 本项目实现：只对 RGB/TIR 外观做随机混合，不改变几何与检测框；使用三路预测的一致性损失。
- 统一批量入口：`experiments/18_public_dg_baselines.py`。
