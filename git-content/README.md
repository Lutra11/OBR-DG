# OBR-DG Official Experiment Package

本目录为独立的 ICAFusion 正式实验包，不含数据集或预训练权重。当前 Full 版本按行人尺度组合 P2、P3、P4 的关系监督，并在配对裁剪时保护中大行人。新版尚未训练或验证精度。

与协议 A 的 12 轮结果对比时，请使用[独立的 12 轮入口](obr-dg/README.md#12-轮协议-a-对比)。下面是 100 轮正式训练命令。

按下方说明备好环境、数据和权重后，从仓库根目录启动两个协议的 Full 训练。

```powershell
Set-Location .\git-content\obr-dg
E:\Project\pcnet-py310\python.exe -u -m obr_dg.formal.run_formal --protocol all --method obr_dg --device 0 --batch-size 4 --workers 2 --output-root E:\OBR-DG\formal_results_full_v3
```

## 固定正式设置

| 项目 | 设置 |
|---|---|
| 基础检测器 | ICAFusion 官方双流 YOLOv5-L |
| ICAFusion 提交 | `6c06b831c70f484b7a434d51cd71e2a2586d1998` |
| 随机种子 | `100`，单种子 |
| 训练轮数 | `100` |
| 输入尺寸 | `640 × 640` |
| 类别 | person / class 0 |
| 模型选择 | 仅源域验证集 |
| 目标域 | 仅训练完成后测试 |
| 进度输出 | 实时输出；静默 30 秒输出心跳；每轮结束输出状态 |

正式入口没有 `--seed` 和 `--epochs` 参数，因此不能从命令行改变固定设置。

## 目录结构

```text
.
├── README.md
├── .gitignore
├── validate.ps1
├── dataset/
│   └── README.md
├── obr-dg/
│   ├── README.md
│   ├── requirements.txt
│   ├── obr_dg/
│   │   ├── modules/               # OBR-DG 三项创新的真实训练实现
│   │   └── formal/                # 正式协议、审计、训练和评估
│   ├── third_party/ICAFusion/
│   └── weights/README.md
└── experiments/
    ├── README.md
    ├── _run_experiment.ps1
    ├── E1/
    ├── E2/
    ├── ...
    └── E12/
```

## 使用顺序

1. 按 `dataset/README.md` 准备数据，但不要把数据上传 GitHub。
2. 按 `obr-dg/weights/README.md` 准备预训练权重。
3. 先运行根目录 `validate.ps1`，确认审计和交叉验证均为 `PASS`。
4. 根据 `experiments/README.md` 进入对应 E 编号运行 `run.ps1`。

## 不包含的实验

OA-DG、Single-DGOD、DivAlign、SWAD、C2Former、TFDet、E2E-MFD 和 M-SpecGene 尚未作为官方实现接入本仓库，因此不提供伪实现。它们应从各自官方仓库按相同协议复现后再汇总结果。

