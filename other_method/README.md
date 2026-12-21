# Comparison Methods

本目录为 v4 正文对比实验的统一入口。每个方法占一个独立文件夹，并按以下两类管理。

## 可直接运行的统一框架基线

`augmix`、`mixstyle`、`modality_dropout`、`feature_l1` 已接入 OBR-DG 的同一数据划分、Tiny RGBT 检测器和评价器。每个目录中的 `run.py` 可运行单一方法；实验 18 可一次完成两个协议与多随机种子实验。

## 外部官方框架方法

`swad`、`l2a_ot`、`single_dgod`、`divalign`、`baanet`、`c2former`、`daff`、`tfdet`、`mmpedet`、`e2e_mfd`、`m_specgene` 使用独立研究框架，不能在未适配的情况下冒充同框架复现。每个目录提供：

- `README.md`：论文来源、官方源码状态和复现注意事项。
- `results.csv`：Protocol A/B 同划分复现结果导入模板。

填写外部结果后，运行实验 18、19、20 即可生成正文汇总表。详细来源见 `METHOD_SOURCES.md`，字段定义见 `RESULTS_SCHEMA.md`。

所有正文数值必须来自相同训练/测试划分、相同类别定义和相同 AP 评价器。原论文在其他数据集上的公开数值只能放入相关工作，不能填入本项目主对比表。
