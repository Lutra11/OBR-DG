# Complete Run Commands

All commands below are executed from the repository root,
with the environment activated (`python` on PATH). Replace `<repo>` with the
absolute path of this repository if you prefer absolute paths.

Dataset root convention: `./dataset` (see [README.md](README.md) for the
expected layout). Outputs go to `./results` by convention; every script also
accepts a custom `--output-root`.

> Tip: for a first smoke test, append
> `--epochs 1 --batch-size 1 --image-size 128 --max-train-samples 8 --max-eval-samples 8 --workers 0 --device cpu`
> to any command.

---

## 1. OBR-DG core method (`OBR-DG_method`)

### Full training on this Windows workspace

The following PowerShell commands use the ICAFusion-compatible detector in this
checkout. Run either protocol independently. The local interpreter below has
PyTorch 1.12.0+cu116, older than the requirements file. Compatibility is untested.

```powershell
Set-Location D:\obr-dg
$python = 'E:\Project\pcnet-py310\python.exe'
$full = @('OBR-DG_method\train.py', '--dataset-root', 'E:\OBR-DG\dataset',
          '--output-root', '.\results', '--table', 'full', '--detector', 'icafusion',
          '--method', 'obr_dg', '--relation-graph', 'full', '--epochs', '100',
          '--image-size', '512', '--batch-size', '4', '--lr', '0.0005',
          '--val-fraction', '0.05', '--val-interval', '5', '--device', 'cuda')
& $python -u @full --source llvip --targets 'cvc,flir'
& $python -u @full --source flir --targets 'llvip,cvc'
```

The full run uses mixed MCPDA policies, paired scale augmentation, focal
objectness, GIoU regression, IoU-aware confidence, and warmup followed by cosine
learning-rate decay. These training changes affect comparisons with earlier runs.
The full ICAFusion-compatible model now merges stride-8 context with stride-4
features. The decoder keeps the same six channels, with a denser grid. Older
checkpoints are detected automatically by the evaluation entry point.

The commands aim to hold out 5% of source training pairs using the run seed.
Groups of 100 consecutive frame numbers stay together when multiple groups exist.
The exact counts are reported in the run metrics.
After relation warmup, validation selects the student with the highest mean of
source AP50 and AP75. The last epoch is always considered. Target testing starts
after selection. Each run writes `model.pt`, `history.json`, and `metrics.json`
under `results/full/obr_dg_<source>_seed42/`. Use `--val-fraction 0` to train on
every source image and keep the final epoch.

### Protocol A — LLVIP as the only source domain

```bash
python OBR-DG_method/train.py \
    --dataset-root ./dataset --output-root ./results \
    --detector icafusion --method obr_dg \
    --source llvip --targets cvc,flir \
    --epochs 100 --batch-size 4 --image-size 416 --device cuda
```

### Protocol B — Aligned-FLIR as the only source domain

```bash
python OBR-DG_method/train.py \
    --dataset-root ./dataset --output-root ./results \
    --detector icafusion --method obr_dg \
    --source flir --targets llvip,cvc \
    --epochs 100 --batch-size 4 --image-size 416 --device cuda
```

(`run_obr_dg.py` is an alias of `train.py` and takes the same arguments.)

### Evaluate a trained checkpoint

```bash
python OBR-DG_method/eval.py \
    --checkpoint ./results/<table>/<method>_<source>_seed<seed>/model.pt \
    --dataset-root ./dataset --dataset llvip --split test \
    --method obr_dg --detector icafusion --device cuda
```

### Key hyperparameters (CLI overridable)

| Flag | Default | Meaning |
|---|---|---|
| `--lambda-rel` | 0.1 | Relation-consistency loss weight |
| `--warmup-epochs` | 5 | Warmup before consistency ramp |
| `--ramp-epochs` | 10 | Consistency ramp length |
| `--ema-decay` | 0.999 | EMA teacher decay |
| `--bg-eta` | 0.25 | Relative loss weight for cross-modal background edges |
| `--val-fraction` | 0 | Fraction held out from the source training split |
| `--val-interval` | 5 | Epoch interval for source validation |
| `--bg-expand` | 1.5 | Background region expansion factor |
| `--relation-graph` | full | Relation graph variant |
| `--seed` | 42 | Random seed |

---

## 2. Main-text Tables 1–6 (`compared_experiments`)

Each table has one independent entry script.

```bash
# Table 1 — Protocol A comparison (LLVIP source)
python compared_experiments/table1_protocol_a.py \
    --dataset-root ./dataset --output-root ./results \
    --epochs 100 --batch-size 8 --image-size 416 --device cuda

# Table 2 — Protocol B comparison (Aligned-FLIR source)
python compared_experiments/table2_protocol_b.py \
    --dataset-root ./dataset --output-root ./results \
    --epochs 100 --batch-size 8 --image-size 416 --device cuda

# Table 3 — aggregate Tables 1 + 2 (run after both finish)
python compared_experiments/table3_summary.py --output-root ./results

# Table 4 — core module ablation
python compared_experiments/table4_ablation.py \
    --dataset-root ./dataset --output-root ./results \
    --epochs 100 --batch-size 8 --image-size 416 --device cuda

# Table 5 — consistency-type comparison
python compared_experiments/table5_consistency.py \
    --dataset-root ./dataset --output-root ./results \
    --epochs 100 --batch-size 8 --image-size 416 --device cuda

# Table 6 — complexity and inference overhead (no training)
python compared_experiments/table6_complexity.py \
    --output-root ./results --image-size 416 --device cuda
```

Outputs per experiment:

* Model: `./results/<table>/<method>_<source>_seed<seed>/model.pt`
* Metrics: `./results/<table>/<method>_<source>_seed<seed>/metrics.json`
* Table CSV: `./results/<table>/table_results.csv`

Method names: `rgb_only`, `thermal_only`, `source_only`, `mixstyle`,
`modality_dropout`, `mcpda`, `prediction_consistency`, `feature_l1`,
`direct_rgbt`, `full_gram`, `object_relation`, `obr_dg`.

---

## 3. Final-design experiment suite (`OBR-DG_method/obr_dg/experiments`)

The final paper tables are driven by three group entries:

```bash
cd OBR-DG_method

# Tables 1–6: protocols, detector comparison, DG fair comparison
python -m obr_dg.experiments.30_final_comparisons \
    --dataset-root ../dataset --output-root obr_dg/runs/final_design --device cuda

# Tables 7–10: MCPDA / overall components / consistency / relation-graph ablations
python -m obr_dg.experiments.31_final_ablations \
    --dataset-root ../dataset --output-root obr_dg/runs/final_design --device cuda

# Tables 11–14: Day/Night, scale, multi-seed, complexity
python -m obr_dg.experiments.32_final_analysis \
    --dataset-root ../dataset --output-root obr_dg/runs/final_design --device cuda
```

Fine-grained single-experiment entries (`01`–`26`) cover protocol mains,
module ablation, parameter sensitivity, statistical significance,
modality robustness, subgroup error analysis, and extended complexity. See
`OBR-DG_method/EXPERIMENT_COMMANDS.md`, `OBR-DG_method/FINAL_RUN_COMMANDS.md`,
and `OBR-DG_method/V4_EXPERIMENT_COMMANDS.md` for the full list.

---

## 4. Comparison methods (`other_method`)

### Integrated baselines (same split / detector / evaluator)

```bash
python other_method/augmix/run.py \
    --dataset-root ./dataset --output-root ./results --device cuda
# similarly: mixstyle, modality_dropout, feature_l1
```

Or run all of them for both protocols via experiment 18 (see
`OBR-DG_method/V4_EXPERIMENT_COMMANDS.md`).

### External official-framework methods

`c2former`, `tfdet`, `e2e_mfd`, `m_specgene`, `swad`, `oa_dg`, `single_dgod`,
`divalign`, `baanet`, `daff`, `l2a_ot`, `mmpedet` are executed in their own
frameworks (not redistributed here). For each:

1. Follow the method's `README.md` for the official source.
2. Reproduce the same protocol splits.
3. Fill `other_method/<method>/results.csv` (schema in `RESULTS_SCHEMA.md`).
4. Run experiments 18–20 to import them into the summary tables.

---

## 5. Output locations

* Unified trainer runs: `./results/<table>/<method>_<source>_seed<seed>/`
* Final-design suite: `OBR-DG_method/obr_dg/runs/final_design/`
* Extended experiments `18`–`26`: `OBR-DG_method/obr_dg/runs/<NN>_log/`

All metrics are written as `metrics.json`; every table directory also gets a
`table_results.csv` summary.
