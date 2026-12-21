# OBR-DG experiments run commands

This file records the environment repair commands and the direct commands for running the six manuscript experiment tables.

## 1. Repair the Python environment

Run these commands in PyCharm Terminal or PowerShell:

```powershell
Set-Location E:\OBR-DG\code\OBR-DG_method
E:\Project\environment\Scripts\python.exe -m pip install --upgrade pip
E:\Project\environment\Scripts\python.exe -m pip install -r requirements.txt
```

If you use `cmd.exe`, the first command can be:

```cmd
cd /d E:\OBR-DG\code\OBR-DG_method
```

## 2. Fast smoke test

Use this command first to confirm the training and evaluation pipeline can run:

```powershell
E:\Project\environment\Scripts\python.exe E:\OBR-DG\code\OBR-DG_method\train.py --dataset-root E:\OBR-DG\dataset --output-root E:\OBR-DG\process\results_debug --method obr_dg --source llvip --targets cvc,flir --epochs 1 --batch-size 1 --image-size 128 --max-train-samples 8 --max-eval-samples 8 --workers 0 --device cpu --log-interval 1
```

## 3. Manuscript table commands

The following commands write CSV tables and logs under `E:\OBR-DG\process\results` and `E:\OBR-DG\code\OBR-DG_method\obr_dg\runs`.

### Table 1: Protocol A main comparison

```powershell
E:\Project\environment\Scripts\python.exe E:\OBR-DG\code\OBR-DG_method\obr_dg\experiments\01_protocol_a_main.py --dataset-root E:\OBR-DG\dataset --output-root E:\OBR-DG\process\results --epochs 100 --batch-size 8 --image-size 416 --device cuda --seeds 42
```

### Table 2: Protocol B main comparison

```powershell
E:\Project\environment\Scripts\python.exe E:\OBR-DG\code\OBR-DG_method\obr_dg\experiments\02_protocol_b_main.py --dataset-root E:\OBR-DG\dataset --output-root E:\OBR-DG\process\results --epochs 100 --batch-size 8 --image-size 416 --device cuda --seeds 42
```

### Table 3: Dual-protocol summary

Run Table 1 and Table 2 first, then aggregate:

```powershell
E:\Project\environment\Scripts\python.exe E:\OBR-DG\code\OBR-DG_method\obr_dg\experiments\03_dual_protocol_summary.py --dataset-root E:\OBR-DG\dataset --output-root E:\OBR-DG\process\results --skip-training
```

### Table 4: OBR-DG module ablation

```powershell
E:\Project\environment\Scripts\python.exe E:\OBR-DG\code\OBR-DG_method\obr_dg\experiments\04_module_ablation.py --dataset-root E:\OBR-DG\dataset --output-root E:\OBR-DG\process\results --epochs 100 --batch-size 8 --image-size 416 --device cuda --seeds 42
```

### Table 5: Consistency design comparison

```powershell
E:\Project\environment\Scripts\python.exe E:\OBR-DG\code\OBR-DG_method\obr_dg\experiments\05_consistency_comparison.py --dataset-root E:\OBR-DG\dataset --output-root E:\OBR-DG\process\results --epochs 100 --batch-size 8 --image-size 416 --device cuda --seeds 42
```

### Table 6: Complexity and inference overhead

Run Table 1, Table 4, or Table 5 first so that training-time metrics already exist, then profile:

```powershell
E:\Project\environment\Scripts\python.exe E:\OBR-DG\code\OBR-DG_method\obr_dg\experiments\06_complexity_inference_overhead.py --dataset-root E:\OBR-DG\dataset --output-root E:\OBR-DG\process\results --batch-size 8 --image-size 416 --device cuda --fps-warmup 10 --fps-runs 50
```

## 4. Fast debug versions for all tables

Use these when you only want to test whether the scripts can finish quickly:

```powershell
E:\Project\environment\Scripts\python.exe E:\OBR-DG\code\OBR-DG_method\obr_dg\experiments\01_protocol_a_main.py --dataset-root E:\OBR-DG\dataset --output-root E:\OBR-DG\process\results_debug --epochs 1 --batch-size 1 --image-size 128 --max-train-samples 8 --max-eval-samples 8 --workers 0 --device cpu --seeds 42 --log-interval 1
E:\Project\environment\Scripts\python.exe E:\OBR-DG\code\OBR-DG_method\obr_dg\experiments\02_protocol_b_main.py --dataset-root E:\OBR-DG\dataset --output-root E:\OBR-DG\process\results_debug --epochs 1 --batch-size 1 --image-size 128 --max-train-samples 8 --max-eval-samples 8 --workers 0 --device cpu --seeds 42 --log-interval 1
E:\Project\environment\Scripts\python.exe E:\OBR-DG\code\OBR-DG_method\obr_dg\experiments\03_dual_protocol_summary.py --dataset-root E:\OBR-DG\dataset --output-root E:\OBR-DG\process\results_debug --skip-training
E:\Project\environment\Scripts\python.exe E:\OBR-DG\code\OBR-DG_method\obr_dg\experiments\04_module_ablation.py --dataset-root E:\OBR-DG\dataset --output-root E:\OBR-DG\process\results_debug --epochs 1 --batch-size 1 --image-size 128 --max-train-samples 8 --max-eval-samples 8 --workers 0 --device cpu --seeds 42 --log-interval 1
E:\Project\environment\Scripts\python.exe E:\OBR-DG\code\OBR-DG_method\obr_dg\experiments\05_consistency_comparison.py --dataset-root E:\OBR-DG\dataset --output-root E:\OBR-DG\process\results_debug --epochs 1 --batch-size 1 --image-size 128 --max-train-samples 8 --max-eval-samples 8 --workers 0 --device cpu --seeds 42 --log-interval 1
E:\Project\environment\Scripts\python.exe E:\OBR-DG\code\OBR-DG_method\obr_dg\experiments\06_complexity_inference_overhead.py --dataset-root E:\OBR-DG\dataset --output-root E:\OBR-DG\process\results_debug --batch-size 1 --image-size 128 --device cpu --fps-warmup 1 --fps-runs 3
```

## 5. Supplement experiments

The supplement outputs are saved under `E:\OBR-DG\code\OBR-DG_method\obr_dg\runs`.

### Supplement Table A: MCPDA and OBR-DG multi-seed stability

```powershell
E:\Project\environment\Scripts\python.exe E:\OBR-DG\code\OBR-DG_method\obr_dg\experiments\07_supp_table_a_multiseed_stability.py --dataset-root E:\OBR-DG\dataset --epochs 100 --batch-size 8 --image-size 416 --device cuda --seeds 42,43,44
```

### Supplement Table B: Protocol B lambda_rel ablation

```powershell
E:\Project\environment\Scripts\python.exe E:\OBR-DG\code\OBR-DG_method\obr_dg\experiments\08_supp_table_b_protocol_b_lambda_rel_ablation.py --dataset-root E:\OBR-DG\dataset --epochs 100 --batch-size 8 --image-size 416 --device cuda --seeds 42
```

### Supplement Table C: bg_eta ablation

```powershell
E:\Project\environment\Scripts\python.exe E:\OBR-DG\code\OBR-DG_method\obr_dg\experiments\09_supp_table_c_bg_eta_ablation.py --dataset-root E:\OBR-DG\dataset --epochs 100 --batch-size 8 --image-size 416 --device cuda --seeds 42
```

### Supplement Figure A: detection visualization

Run this after Table 1, Table 4, or Table 5 checkpoints exist:

```powershell
E:\Project\environment\Scripts\python.exe E:\OBR-DG\code\OBR-DG_method\obr_dg\experiments\10_supp_figure_a_detection_visualization.py --dataset-root E:\OBR-DG\dataset --image-size 416 --device cuda --target-dataset cvc --split test --num-samples 4 --conf-thres 0.01 --fallback-topk 3 --checkpoint-root E:\OBR-DG\process\results
```

### Fast supplement debug commands

```powershell
E:\Project\environment\Scripts\python.exe E:\OBR-DG\code\OBR-DG_method\obr_dg\experiments\07_supp_table_a_multiseed_stability.py --dataset-root E:\OBR-DG\dataset --epochs 1 --batch-size 1 --image-size 128 --max-train-samples 2 --max-eval-samples 2 --workers 0 --device cpu --seeds 42,43 --log-interval 1
E:\Project\environment\Scripts\python.exe E:\OBR-DG\code\OBR-DG_method\obr_dg\experiments\08_supp_table_b_protocol_b_lambda_rel_ablation.py --dataset-root E:\OBR-DG\dataset --epochs 1 --batch-size 1 --image-size 128 --max-train-samples 2 --max-eval-samples 2 --workers 0 --device cpu --seeds 42 --log-interval 1
E:\Project\environment\Scripts\python.exe E:\OBR-DG\code\OBR-DG_method\obr_dg\experiments\09_supp_table_c_bg_eta_ablation.py --dataset-root E:\OBR-DG\dataset --epochs 1 --batch-size 1 --image-size 128 --max-train-samples 2 --max-eval-samples 2 --workers 0 --device cpu --seeds 42 --log-interval 1
E:\Project\environment\Scripts\python.exe E:\OBR-DG\code\OBR-DG_method\obr_dg\experiments\10_supp_figure_a_detection_visualization.py --dataset-root E:\OBR-DG\dataset --image-size 128 --device cpu --target-dataset cvc --split test --num-samples 2 --conf-thres 0.01 --fallback-topk 3 --checkpoint-root E:\OBR-DG\process\results
```

## 6. Final paper-level experiments

These scripts generate the final paper-level results under `E:\OBR-DG\code\OBR-DG_method\obr_dg\runs\11_log` to `16_log`.

### 11. Final Main Table

Source Only / Final Method with three seeds under Protocol A and Protocol B. Self-module comparisons are kept in the ablation experiments.

```powershell
E:\Project\environment\Scripts\python.exe E:\OBR-DG\code\OBR-DG_method\obr_dg\experiments\11_final_main_table.py --dataset-root E:\OBR-DG\dataset --epochs 100 --batch-size 8 --image-size 416 --device cuda --seeds 42,43,44
```

### 12. Final Protocol A/B Summary

Run 11 first, then aggregate:

```powershell
E:\Project\environment\Scripts\python.exe E:\OBR-DG\code\OBR-DG_method\obr_dg\experiments\12_final_protocol_ab_summary.py
```

### 13. Object Relation Ablation

```powershell
E:\Project\environment\Scripts\python.exe E:\OBR-DG\code\OBR-DG_method\obr_dg\experiments\13_object_relation_ablation.py --dataset-root E:\OBR-DG\dataset --epochs 100 --batch-size 8 --image-size 416 --device cuda --seeds 42,43,44
```

### 14. Parameter Sensitivity

Default runs both Protocol A and Protocol B with `lambda_rel=0.02,0.05,0.1,0.2` and `bg_eta=0.05`.

```powershell
E:\Project\environment\Scripts\python.exe E:\OBR-DG\code\OBR-DG_method\obr_dg\experiments\14_parameter_sensitivity.py --dataset-root E:\OBR-DG\dataset --epochs 100 --batch-size 8 --image-size 416 --device cuda --seeds 42 --sensitivity-protocol all
```

To run only Protocol B:

```powershell
E:\Project\environment\Scripts\python.exe E:\OBR-DG\code\OBR-DG_method\obr_dg\experiments\14_parameter_sensitivity.py --dataset-root E:\OBR-DG\dataset --epochs 100 --batch-size 8 --image-size 416 --device cuda --seeds 42 --sensitivity-protocol b
```

### 15. Final Complexity

Run 11 first so training-time metrics are available:

```powershell
E:\Project\environment\Scripts\python.exe E:\OBR-DG\code\OBR-DG_method\obr_dg\experiments\15_final_complexity.py --image-size 416 --batch-size 8 --device cuda --fps-warmup 10 --fps-runs 50
```

### 16. Final Visualization

Run 11 first for final checkpoints. The figure includes detection results and a target-region relation graph.

```powershell
E:\Project\environment\Scripts\python.exe E:\OBR-DG\code\OBR-DG_method\obr_dg\experiments\16_final_visualization.py --dataset-root E:\OBR-DG\dataset --image-size 416 --device cuda --target-dataset cvc --split test --num-samples 4 --conf-thres 0.01 --fallback-topk 3
```

### Fast final debug commands

```powershell
E:\Project\environment\Scripts\python.exe E:\OBR-DG\code\OBR-DG_method\obr_dg\experiments\11_final_main_table.py --dataset-root E:\OBR-DG\dataset --epochs 1 --batch-size 1 --image-size 128 --max-train-samples 2 --max-eval-samples 2 --workers 0 --device cpu --seeds 42 --log-interval 1
E:\Project\environment\Scripts\python.exe E:\OBR-DG\code\OBR-DG_method\obr_dg\experiments\12_final_protocol_ab_summary.py
E:\Project\environment\Scripts\python.exe E:\OBR-DG\code\OBR-DG_method\obr_dg\experiments\13_object_relation_ablation.py --dataset-root E:\OBR-DG\dataset --epochs 1 --batch-size 1 --image-size 128 --max-train-samples 2 --max-eval-samples 2 --workers 0 --device cpu --seeds 42 --log-interval 1
E:\Project\environment\Scripts\python.exe E:\OBR-DG\code\OBR-DG_method\obr_dg\experiments\14_parameter_sensitivity.py --dataset-root E:\OBR-DG\dataset --epochs 1 --batch-size 1 --image-size 128 --max-train-samples 2 --max-eval-samples 2 --workers 0 --device cpu --seeds 42 --sensitivity-protocol b --log-interval 1
E:\Project\environment\Scripts\python.exe E:\OBR-DG\code\OBR-DG_method\obr_dg\experiments\15_final_complexity.py --image-size 128 --batch-size 1 --device cpu --fps-warmup 1 --fps-runs 3
E:\Project\environment\Scripts\python.exe E:\OBR-DG\code\OBR-DG_method\obr_dg\experiments\16_final_visualization.py --dataset-root E:\OBR-DG\dataset --image-size 128 --device cpu --target-dataset cvc --split test --num-samples 1 --conf-thres 0.01 --fallback-topk 3
```

