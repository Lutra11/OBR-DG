# Datasets

本目录只记录数据集名称和来源。数据文件、标签、缓存以及处理后的图像均不得提交到 GitHub。

| 数据集 | 本实验用途 | 原始来源 |
|---|---|---|
| LLVIP | Protocol A 源域；Protocol B 未见目标域 | LLVIP 官方项目：https://github.com/bupt-ai-cz/LLVIP |
| CVC-14 | Protocol A/B 未见目标域 | Computer Vision Center (UAB)，原始论文：https://pmc.ncbi.nlm.nih.gov/articles/PMC4934246/ |
| FLIR ADAS / Aligned-FLIR | Protocol B 源域；Protocol A 未见目标域 | FLIR ADAS 官方数据页：https://oem.flir.com/solutions/automotive/adas-dataset-form/ |

本地正式实验使用目录：

```text
E:\OBR-DG\dataset\LLVIP\LLVIP
E:\OBR-DG\dataset\CVC-14\CVC-14
E:\OBR-DG\dataset\FLIR-align-3class\FLIR-align-3class
```

每个数据集包含配对的 `visible/{train,test}`、`infrared/{train,test}` 和 YOLO 格式 `labels/{train,test}`。Aligned-FLIR 是从 FLIR ADAS 派生的配准版本；发布论文或代码时应同时说明具体配准和标签转换流程，并遵守原数据集许可。

