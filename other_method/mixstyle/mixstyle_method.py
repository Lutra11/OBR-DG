import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[2] / "OBR-DG_method"))

from obr_core import ExperimentConfig, train_one


def run_mixstyle():
    cfg = ExperimentConfig(method="mixstyle", table="other_mixstyle")
    return train_one(cfg)


if __name__ == "__main__":
    run_mixstyle()
