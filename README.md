# OBR-DG

The [full ICAFusion experiment package](git-content/README.md) contains the
dual-stream YOLOv5-L implementation and the fixed 640-pixel protocols.
The [lightweight implementation](OBR-DG_method/README.md) uses a separate
environment and a stride-4 detection grid for the full model. Run each entry
from its documented working directory. The two implementations have different
checkpoint formats.

**Object–Background Relation Consistency for Single-Source Domain Generalized RGB-T Pedestrian Detection**

This repository contains the complete, runnable code of the OBR-DG project:
single-source domain generalization (DG) for RGB-Thermal (RGB-T) pedestrian
detection, evaluated with two strict protocols (A: LLVIP → CVC-14 / Aligned-FLIR,
B: Aligned-FLIR → LLVIP / CVC-14).

> ⚠️ Target-domain images, labels, and statistics are never used during
> training, hyperparameter selection, checkpoint selection, or early stopping.

---

## Repository layout

```text
OBR-DG/
├── OBR-DG_method/                 # Core method (layered Python package)
│   ├── train.py                   # Single-run training entry
│   ├── eval.py                    # Checkpoint evaluation entry
│   ├── run_obr_dg.py              # Alias of train.py
│   ├── obr_core.py                # Backward-compatible import wrapper
│   ├── requirements.txt
│   └── obr_dg/                    # The layered package
│       ├── config/                #   ExperimentConfig + CLI parsing
│       ├── data/                  #   RGB-T dataset loading + synchronized transforms
│       ├── models/               #   Detectors (ICAFusion-compatible, Tiny RGBT, YOLO11-RGBT)
│       ├── methods/              #   OBR-DG components (MCPDA, EMA teacher, OBRC, AugMix)
│       ├── losses/                #   Detection loss + consistency losses
│       ├── engine/                #   Training loop + AP evaluator
│       ├── experiments/           #   All paper experiment scripts (see below)
│       └── utils/                 #   Boxes / IoU / NMS, IO, seeding
├── compared_experiments/          # One entry per main-text table (Tables 1–6)
├── other_method/                  # Comparison methods
│   ├── augmix/ mixstyle/ modality_dropout/ feature_l1/   # Integrated baselines (runnable)
│   └── <external method>/        # External official-framework methods: README + results.csv templates
├── RUN_COMMANDS.md                # Complete runnable commands (all tables)
├── README.md
└── .gitignore
```

### Layered design of the `obr_dg` package

| Layer | Directory | Responsibility |
|---|---|---|
| Configuration | `obr_dg/config` | `ExperimentConfig` dataclass, CLI argument parsing, dataset name aliases |
| Data | `obr_dg/data` | LLVIP / CVC-14 / Aligned-FLIR RGB-T reading, synchronized geometric transforms |
| Models | `obr_dg/models` | Detector factory: ICAFusion-compatible detector (default), Tiny RGBT detector, YOLO11-RGBT |
| Methods | `obr_dg/methods` | OBR-DG algorithmic components: MCPDA (modality-aware pseudo-domain augmentation), EMA teacher, OBRC (object–background relation consistency), AugMix |
| Losses | `obr_dg/losses` | Detection loss; prediction / feature / Gram consistency contrast |
| Engine | `obr_dg/engine` | Trainer main loop and AP evaluation |
| Experiments | `obr_dg/experiments` | Numbered experiment scripts driving the paper tables |
| Utilities | `obr_dg/utils` | IoU / NMS / box conversion, JSON/CSV IO, random seeds |

---

## Requirements

* Python 3.10+
* PyTorch 2.x (CUDA recommended)

```bash
cd OBR-DG_method
pip install -r requirements.txt
```

`requirements.txt` pins `torch==2.11.0+cu128` / `torchvision==0.26.0+cu128`; adjust
the version and the `--extra-index-url` to match your local CUDA toolkit.

---

## Dataset preparation

Raw datasets are **not** included in this repository. Download them from the
official sources and place them under a local `dataset/` folder:

| Dataset | Link |
|---|---|
| LLVIP | <https://bupt-ai-cz.github.io/LLVIP/> |
| CVC-14 | <http://adas.cvc.uab.es/elektra/enigma-portfolio/cvc-14-visible-fir-day-night-pedestrian-sequence-dataset/> |
| Aligned-FLIR | <https://drive.google.com/file/d/1tvS1vDJkKfxhE1F9DPA_hU4_fCIwz-Rk/view?usp=sharing> |

Expected layout (see `OBR-DG_method/dataset/DATASET.md` for details):

```text
dataset/
├── LLVIP/LLVIP/{visible,infrared,labels}/{train,test}
├── CVC-14/CVC-14/{visible,infrared,labels}/{train,test}
└── FLIR-align-3class/FLIR-align-3class/{visible,infrared,labels}/{train,test}
```

Labels use YOLO format (`class cx cy w h`, normalized; `class=0` = person).

Experimental protocols:

| Protocol | Source domain (train) | Target domains (test only) |
|---|---|---|
| A | LLVIP | CVC-14, Aligned-FLIR |
| B | Aligned-FLIR | LLVIP, CVC-14 |

---

## Quick start

Smoke test on CPU (tiny subset, 1 epoch):

```bash
cd OBR-DG_method
python train.py --dataset-root ../dataset --output-root ../results_debug \
    --method obr_dg --source llvip --targets cvc,flir \
    --epochs 1 --batch-size 1 --image-size 128 \
    --max-train-samples 8 --max-eval-samples 8 --workers 0 --device cpu
```

Formal training, Protocol A (LLVIP as the only source domain):

```bash
python train.py --dataset-root ../dataset --output-root ../results \
    --detector icafusion --method obr_dg --source llvip --targets cvc,flir \
    --epochs 100 --batch-size 4 --image-size 416 --device cuda
```

Protocol B (Aligned-FLIR as the only source domain):

```bash
python train.py --dataset-root ../dataset --output-root ../results \
    --detector icafusion --method obr_dg --source flir --targets llvip,cvc \
    --epochs 100 --batch-size 4 --image-size 416 --device cuda
```

Evaluate a checkpoint:

```bash
python eval.py --checkpoint ../results/<table>/<run>/model.pt \
    --dataset-root ../dataset --dataset llvip --split test \
    --method obr_dg --detector icafusion --device cuda
```

> Note: the built-in default paths in `config/defaults.py` point to the original
> development machine (`E:\OBR-DG\...`). Always pass `--dataset-root` and
> `--output-root` explicitly, as in all commands above and in
> [RUN_COMMANDS.md](RUN_COMMANDS.md).

---

## Paper experiments

All runnable commands are collected in [RUN_COMMANDS.md](RUN_COMMANDS.md).

### Main-text tables (Tables 1–6) — `compared_experiments/`

| Script | Content |
|---|---|
| `table1_protocol_a.py` | Protocol A comparison (LLVIP source) |
| `table2_protocol_b.py` | Protocol B comparison (Aligned-FLIR source) |
| `table3_summary.py` | Aggregates finished Table 1 / Table 2 runs |
| `table4_ablation.py` | Core module ablation |
| `table5_consistency.py` | Consistency-type comparison |
| `table6_complexity.py` | Params / GFLOPs / FPS complexity |

Method names accepted by the trainer: `rgb_only`, `thermal_only`, `source_only`,
`augmix`, `mixstyle`, `modality_dropout`, `mcpda`, `prediction_consistency`,
`feature_l1`, `direct_rgbt`, `full_gram`, `object_relation`, `obr_dg`, plus the
ablation variants listed in `OBR-DG_method/README.md`.

### Extended experiment suite — `OBR-DG_method/obr_dg/experiments/`

| Group | Entry | Output |
|---|---|---|
| Final comparisons (Tables 1–6) | `30_final_comparisons.py` | `obr_dg/runs/final_design` |
| Final ablations (Tables 7–10) | `31_final_ablations.py` | same |
| Final analysis (Tables 11–14) | `32_final_analysis.py` | same |

Numbered scripts `01`–`26` provide fine-grained single-experiment entries
(protocol mains, module ablation, sensitivity, robustness, subgroup error
analysis, statistical significance, extended complexity, …). See
`OBR-DG_method/EXPERIMENT_COMMANDS.md`, `FINAL_RUN_COMMANDS.md`, and
`V4_EXPERIMENT_COMMANDS.md` inside `OBR-DG_method/`.

### Comparison methods — `other_method/`

* **Integrated baselines** (`augmix`, `mixstyle`, `modality_dropout`,
  `feature_l1`) run under the same data split, detector, and evaluator via their
  `run.py` scripts (see `_run_integrated.py`).
* **External official-framework methods** (`c2former`, `tfdet`, `e2e_mfd`,
  `m_specgene`, `swad`, `oa_dg`, `single_dgod`, `divalign`, `baanet`, `daff`,
  `l2a_ot`, `mmpedet`) are **not** reimplemented inside this framework. Each
  folder contains a `README.md` describing the paper and reproduction caveats
  and a `results.csv` import template. Fill in the same-split results and run
  experiments 18–20 to include them in the summary tables. Third-party source
  code is not redistributed here; see `METHOD_SOURCES.md` for official links.

All main-text numbers must come from identical train/test splits, identical
class definitions, and the same AP evaluator.

---

## Notes

* `icafusion_detector.py` is an ICAFusion-**compatible** implementation for
  this training interface. It ships no third-party pretrained weights. To use
  the official ICAFusion, replace that file while keeping the interface
  `pred, features = model(rgb, tir)` with
  `features = {"rgb": F_R, "tir": F_T, "fused": F_F}`; MCPDA / EMA / OBRC,
  the trainer, and the evaluator will keep working.
* Do not commit raw datasets, checkpoints (`*.pt`), or generated results.
  The provided `.gitignore` already excludes them.

## License

For research use. Add a LICENSE file before public release if needed.
