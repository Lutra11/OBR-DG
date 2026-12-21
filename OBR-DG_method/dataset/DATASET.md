# Dataset Preparation

This repository does not include raw dataset files. Please download the RGB-T pedestrian detection datasets from their official or public sources and place them under:

```text
E:\OBR-DG\dataset
```

The expected local directory layout is:

```text
E:\OBR-DG\dataset
├── LLVIP
│   └── LLVIP
│       ├── visible
│       │   ├── train
│       │   └── test
│       ├── infrared
│       │   ├── train
│       │   └── test
│       └── labels
│           ├── train
│           └── test
├── CVC-14
│   └── CVC-14
│       ├── visible
│       ├── infrared
│       └── labels
└── FLIR-align-3class
    └── FLIR-align-3class
        ├── visible
        ├── infrared
        └── labels
```

## Download Links

| Dataset | Link | Notes |
|---|---|---|
| LLVIP | https://bupt-ai-cz.github.io/LLVIP/ | Official LLVIP project page. |
| CVC-14 | http://adas.cvc.uab.es/elektra/enigma-portfolio/cvc-14-visible-fir-day-night-pedestrian-sequence-dataset/ | Official CVC-14 dataset page. |
| Aligned-FLIR | https://drive.google.com/file/d/1tvS1vDJkKfxhE1F9DPA_hU4_fCIwz-Rk/view?usp=sharing | Public aligned FLIR RGB-T version used by this project. |

## Label Format

The current training code expects YOLO-style labels:

```text
class cx cy w h
```

where `class=0` denotes `person`, and `cx`, `cy`, `w`, `h` are normalized by image width and height.

## Experimental Protocols

The paper uses strict single-source domain generalization protocols:

| Protocol | Source Domain | Target Domain 1 | Target Domain 2 |
|---|---|---|---|
| A | LLVIP Train | CVC-14 Test | Aligned-FLIR Test |
| B | Aligned-FLIR Train | LLVIP Test | CVC-14 Test |

Target-domain images, labels, and statistics must not be used during training, hyperparameter selection, checkpoint selection, or early stopping.

## Important Notes

- Do not commit raw images, labels, zip files, model checkpoints, or generated results to GitHub.
- Keep all raw datasets under `E:\OBR-DG\dataset`.
- Keep experiment outputs under `E:\OBR-DG\process\results`.
- Use the same converted labels and evaluation script for all compared methods.
