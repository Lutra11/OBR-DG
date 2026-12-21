import argparse
from dataclasses import asdict, dataclass
from typing import List, Optional, Sequence


DATASET_ALIASES = {
    "llvip": "LLVIP",
    "cvc": "CVC-14",
    "cvc14": "CVC-14",
    "cvc-14": "CVC-14",
    "flir": "FLIR-align-3class",
    "aligned-flir": "FLIR-align-3class",
}


def normalize_dataset_name(name: str) -> str:
    key = name.lower().replace("_", "-")
    return DATASET_ALIASES.get(key, name)


@dataclass
class ExperimentConfig:
    dataset_root: str = r"E:\OBR-DG\dataset"
    output_root: str = r"E:\OBR-DG\process\results"
    source: str = "llvip"
    targets: str = "cvc,flir"
    method: str = "source_only"
    detector: str = "icafusion"
    table: str = "manual"
    epochs: int = 100
    batch_size: int = 4
    image_size: int = 416
    lr: float = 1e-3
    weight_decay: float = 5e-4
    workers: int = 2
    seed: int = 42
    device: str = "cuda"
    max_train_samples: int = 0
    max_eval_samples: int = 0
    val_fraction: float = 0.0
    val_interval: int = 5
    lambda_rel: float = 0.1
    warmup_epochs: int = 5
    ramp_epochs: int = 10
    ema_decay: float = 0.999
    bg_eta: float = 0.25
    bg_expand: float = 1.5
    relation_graph: str = "full"
    consistency: str = "none"
    augmix_jsd_weight: float = 12.0
    progress_interval_sec: int = 30
    resume: str = ""

    @property
    def source_name(self) -> str:
        return normalize_dataset_name(self.source)

    @property
    def target_list(self) -> List[str]:
        return [normalize_dataset_name(x.strip()) for x in self.targets.split(",") if x.strip()]


def parse_args(argv: Optional[Sequence[str]] = None) -> ExperimentConfig:
    parser = argparse.ArgumentParser(description="OBR-DG RGB-T domain generalization runner")
    for field_name, default in asdict(ExperimentConfig()).items():
        parser.add_argument("--" + field_name.replace("_", "-"), type=type(default), default=default)
    return ExperimentConfig(**vars(parser.parse_args(argv)))
