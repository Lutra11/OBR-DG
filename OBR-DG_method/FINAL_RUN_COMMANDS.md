# Final OBR-DG Experiments: Run and Rebuild Commands

> Legacy note: this file documents the earlier reduced experiment workflow.
> The confirmed Table 1-14 design is now implemented in `FINAL_EXPERIMENT_COMMANDS.md`.
> Use that file for new experiments.

## Script

The final repair script has been added to:

```text
E:\OBR-DG\code\OBR-DG_method\obr_dg\experiments\17_final_run_complete_and_rebuild_tables.py
```

It performs three jobs:

1. Reuse existing `runs\11_log` results.
2. Skip finished runs and train only missing Protocol A/B, 3-seed combinations.
3. Rebuild final paper tables:
   - `runs\11_log\final_main_table\final_main_table_rebuilt.csv`
   - `runs\11_log\final_protocol_ab_summary\final_protocol_ab_summary_rebuilt.csv`
   - `runs\11_log\recommended_manuscript_claim.md`

## Check Existing Results Without Training

Run this first to see which runs are missing:

```powershell
Set-Location -LiteralPath 'E:\OBR-DG\code\OBR-DG_method'
E:\Project\environment\Scripts\python.exe -m obr_dg.experiments.17_final_run_complete_and_rebuild_tables --dataset-root E:\OBR-DG\dataset --device cpu --skip-training --seeds 42,43,44
```

Current checked status:

```text
Protocol A: complete, 12/12 runs exist.
Protocol B: incomplete, 14/24 total final runs exist.
Missing runs: 10
  - Protocol B Source Only seed 44
  - Protocol B MCPDA seeds 42,43,44
  - Protocol B Object Relation seeds 42,43,44
  - Protocol B Final Method seeds 42,43,44
```

## Run Missing Final Experiments

Use this command to train only missing runs and rebuild the final tables:

```powershell
Set-Location -LiteralPath 'E:\OBR-DG\code\OBR-DG_method'
E:\Project\environment\Scripts\python.exe -m obr_dg.experiments.17_final_run_complete_and_rebuild_tables --dataset-root E:\OBR-DG\dataset --device cuda --seeds 42,43,44
```

If CUDA is not available or PyTorch cannot use the GPU, run the CPU version:

```powershell
Set-Location -LiteralPath 'E:\OBR-DG\code\OBR-DG_method'
E:\Project\environment\Scripts\python.exe -m obr_dg.experiments.17_final_run_complete_and_rebuild_tables --dataset-root E:\OBR-DG\dataset --device cpu --seeds 42,43,44
```

## Faster Debug Run

Use this only to test that the script runs. Do not use debug results in the paper.

```powershell
Set-Location -LiteralPath 'E:\OBR-DG\code\OBR-DG_method'
E:\Project\environment\Scripts\python.exe -m obr_dg.experiments.17_final_run_complete_and_rebuild_tables --dataset-root E:\OBR-DG\dataset --device cpu --seeds 42 --epochs 1 --max-train-samples 32 --max-eval-samples 32
```

## PyCharm Setup

Use these settings in PyCharm:

```text
Script path:
E:\OBR-DG\code\OBR-DG_method\obr_dg\experiments\17_final_run_complete_and_rebuild_tables.py

Working directory:
E:\OBR-DG\code\OBR-DG_method

Python interpreter:
E:\Project\environment\Scripts\python.exe

Parameters:
--dataset-root E:\OBR-DG\dataset --device cuda --seeds 42,43,44
```

For CPU:

```text
--dataset-root E:\OBR-DG\dataset --device cpu --seeds 42,43,44
```

## Output Files

After the run finishes, use these files for the paper:

```text
E:\OBR-DG\code\OBR-DG_method\obr_dg\runs\11_log\final_main_table\final_main_table_rebuilt.csv
E:\OBR-DG\code\OBR-DG_method\obr_dg\runs\11_log\final_protocol_ab_summary\final_protocol_ab_summary_rebuilt.csv
E:\OBR-DG\code\OBR-DG_method\obr_dg\runs\11_log\recommended_manuscript_claim.md
```

