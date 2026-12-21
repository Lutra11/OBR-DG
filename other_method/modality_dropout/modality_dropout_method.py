import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[2] / "OBR-DG_method"))

from obr_core import ExperimentConfig, train_one


def run_modality_dropout():
    cfg = ExperimentConfig(method="modality_dropout", table="other_modality_dropout")
    return train_one(cfg)


if __name__ == "__main__":
    run_modality_dropout()
