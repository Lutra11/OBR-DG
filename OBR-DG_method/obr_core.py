"""Backward-compatible imports for earlier experiment scripts.

New code should import from the structured ``obr_dg`` package directly.
"""

from obr_dg.config.defaults import ExperimentConfig, normalize_dataset_name, parse_args
from obr_dg.data.rgbt_dataset import RGBTDetectionDataset, collate_fn
from obr_dg.engine.evaluator import decode_predictions, evaluate_ap, evaluate_dataset
from obr_dg.engine.trainer import train_one
from obr_dg.experiments.protocols import run_methods
from obr_dg.models.tiny_rgbt_detector import TinyRGBTDetector, make_model
from obr_dg.utils.io import collect_result_rows, write_csv


def main() -> None:
    from train import main as train_main

    train_main()


if __name__ == "__main__":
    main()
