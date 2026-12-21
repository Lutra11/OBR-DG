# V4 补充实验运行命令

以下命令均使用项目解释器 `E:\Project\environment\Scripts\python.exe`，输出自动保存在 `E:\OBR-DG\code\OBR-DG_method\obr_dg\runs`。正式论文统一使用 `seeds=42,43,44`、`image-size=416`、`epochs=30`；若正文采用不同训练预算，应一次性同步修改所有训练命令。

## 18 公共 DG 与鲁棒性基线

```powershell
E:\Project\environment\Scripts\python.exe E:\OBR-DG\code\OBR-DG_method\obr_dg\experiments\18_public_dg_baselines.py --dataset-root E:\OBR-DG\dataset --device cuda --epochs 100 --batch-size 8 --image-size 416 --workers 2 --seeds "42,43,44"
```

只重新汇总已有结果和外部 `results.csv`：

```powershell
E:\Project\environment\Scripts\python.exe E:\OBR-DG\code\OBR-DG_method\obr_dg\experiments\18_public_dg_baselines.py --skip-training --seeds "42,43,44"
```

## 19 RGB-T 外部方法对比

先填写 `E:\OBR-DG\code\other_method\<method>\results.csv`，再运行：

```powershell
E:\Project\environment\Scripts\python.exe E:\OBR-DG\code\OBR-DG_method\obr_dg\experiments\19_rgbt_external_comparison.py
```

## 20 跨检测器迁移

训练当前 Tiny RGBT 检测器上的 Source Only 与 OBR-DG，并合并外部检测器结果：

```powershell
E:\Project\environment\Scripts\python.exe E:\OBR-DG\code\OBR-DG_method\obr_dg\experiments\20_detector_transfer.py --dataset-root E:\OBR-DG\dataset --device cuda --epochs 100 --batch-size 8 --image-size 416 --workers 2 --seeds "42,43,44" --run-current-detector
```

只根据现有结果重建表格：

```powershell
E:\Project\environment\Scripts\python.exe E:\OBR-DG\code\OBR-DG_method\obr_dg\experiments\20_detector_transfer.py --skip-training
```

## 21 统计显著性

应在实验 18 完成三随机种子后运行：

```powershell
E:\Project\environment\Scripts\python.exe E:\OBR-DG\code\OBR-DG_method\obr_dg\experiments\21_statistical_significance.py --metrics-roots "E:\OBR-DG\code\OBR-DG_method\obr_dg\runs\18_log,E:\OBR-DG\code\OBR-DG_method\obr_dg\runs\11_log" --reference obr_dg --bootstrap 10000
```

## 22 模块交互消融

```powershell
E:\Project\environment\Scripts\python.exe E:\OBR-DG\code\OBR-DG_method\obr_dg\experiments\22_interaction_ablation.py --dataset-root E:\OBR-DG\dataset --device cuda --epochs 100 --batch-size 8 --image-size 416 --workers 2 --seeds "42,43,44"
```

只汇总已有结果：

```powershell
E:\Project\environment\Scripts\python.exe E:\OBR-DG\code\OBR-DG_method\obr_dg\experiments\22_interaction_ablation.py --skip-training --seeds "42,43,44"
```

## 23 模态退化与错位鲁棒性

复用实验 11/18 的模型权重，不重新训练：

```powershell
E:\Project\environment\Scripts\python.exe E:\OBR-DG\code\OBR-DG_method\obr_dg\experiments\23_modality_robustness.py --dataset-root E:\OBR-DG\dataset --device cuda --batch-size 8 --image-size 416 --workers 2 --seeds "42,43,44" --checkpoint-roots "E:\OBR-DG\code\OBR-DG_method\obr_dg\runs\11_log,E:\OBR-DG\code\OBR-DG_method\obr_dg\runs\18_log"
```

## 24 子组与错误分析

不提供元数据时自动生成小/中/大目标三组：

```powershell
E:\Project\environment\Scripts\python.exe E:\OBR-DG\code\OBR-DG_method\obr_dg\experiments\24_subgroup_error_analysis.py --dataset-root E:\OBR-DG\dataset --device cuda --batch-size 8 --image-size 416 --workers 2 --seeds "42,43,44" --checkpoint-roots "E:\OBR-DG\code\OBR-DG_method\obr_dg\runs\11_log,E:\OBR-DG\code\OBR-DG_method\obr_dg\runs\18_log"
```

若已按 `stem,light,occlusion,crowding,alignment_quality` 制作元数据 CSV：

```powershell
E:\Project\environment\Scripts\python.exe E:\OBR-DG\code\OBR-DG_method\obr_dg\experiments\24_subgroup_error_analysis.py --dataset-root E:\OBR-DG\dataset --device cuda --batch-size 8 --image-size 416 --workers 2 --seeds "42,43,44" --metadata-csv E:\OBR-DG\dataset\subgroup_metadata.csv
```

## 25 扩展复杂度与效率

```powershell
E:\Project\environment\Scripts\python.exe E:\OBR-DG\code\OBR-DG_method\obr_dg\experiments\25_extended_complexity.py --device cuda --batch-size 8 --image-size 416 --epochs 100 --fps-warmup 50 --fps-runs 200 --training-metrics-root E:\OBR-DG\code\OBR-DG_method\obr_dg\runs\11_log
```

## 单独运行四个统一框架基线

以下示例为 Protocol A。Protocol B 只需改为 `--source flir --targets llvip,cvc`。

```powershell
E:\Project\environment\Scripts\python.exe E:\OBR-DG\code\other_method\augmix\run.py --dataset-root E:\OBR-DG\dataset --source llvip --targets "cvc,flir" --device cuda --epochs 100 --batch-size 8 --image-size 416 --seed 42
E:\Project\environment\Scripts\python.exe E:\OBR-DG\code\other_method\mixstyle\run.py --dataset-root E:\OBR-DG\dataset --source llvip --targets "cvc,flir" --device cuda --epochs 100 --batch-size 8 --image-size 416 --seed 42
E:\Project\environment\Scripts\python.exe E:\OBR-DG\code\other_method\modality_dropout\run.py --dataset-root E:\OBR-DG\dataset --source llvip --targets "cvc,flir" --device cuda --epochs 100 --batch-size 8 --image-size 416 --seed 42
E:\Project\environment\Scripts\python.exe E:\OBR-DG\code\other_method\feature_l1\run.py --dataset-root E:\OBR-DG\dataset --source llvip --targets "cvc,flir" --device cuda --epochs 100 --batch-size 8 --image-size 416 --seed 42
```

## CPU 冒烟测试

只用于检查代码链路，结果不能写入论文：

```powershell
E:\Project\environment\Scripts\python.exe E:\OBR-DG\code\OBR-DG_method\obr_dg\experiments\18_public_dg_baselines.py --dataset-root E:\OBR-DG\dataset --device cpu --epochs 1 --batch-size 1 --image-size 128 --workers 0 --max-train-samples 8 --max-eval-samples 8 --seeds 42 --methods "source_only,augmix"
```

