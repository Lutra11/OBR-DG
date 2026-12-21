from dataclasses import replace
from pathlib import Path
import sys
from typing import Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[1] / "OBR-DG_method"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from obr_dg.config.defaults import ExperimentConfig, parse_args
from obr_dg.engine.trainer import train_one


def run_integrated(method: str, argv: Sequence[str] | None = None):
    """Run one baseline with the shared data split, detector, and evaluator."""
    cfg = parse_args(argv)
    default_cfg = ExperimentConfig()
    output_root = cfg.output_root
    if output_root == default_cfg.output_root:
        output_root = str(PROJECT_ROOT / "obr_dg" / "runs" / "18_log")
    cfg = replace(
        cfg,
        method=method,
        table=f"individual_baselines/{method}",
        output_root=output_root,
    )
    return train_one(cfg)
