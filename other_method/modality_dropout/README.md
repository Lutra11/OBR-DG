# Modality Dropout

- 状态：已接入本项目统一训练器，可直接运行 `run.py`。
- 来源：多模态学习中的通用模态缺失正则化基线，不对应唯一官方仓库。
- 本项目实现：训练时随机屏蔽 RGB 或热红外模态，评估时使用完整 RGB-T 输入。
- 统一批量入口：`experiments/18_public_dg_baselines.py`。
