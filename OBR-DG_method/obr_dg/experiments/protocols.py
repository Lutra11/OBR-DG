from dataclasses import asdict
from pathlib import Path
from typing import List, Sequence

from obr_dg.config.defaults import ExperimentConfig
from obr_dg.engine.trainer import train_one
from obr_dg.utils.io import write_csv


def run_methods(cfg: ExperimentConfig, methods: Sequence[str], source: str, targets: str, table: str) -> List[dict]:
    rows = []
    for method in methods:
        local_cfg = ExperimentConfig(**asdict(cfg))
        local_cfg.method = method
        local_cfg.source = source
        local_cfg.targets = targets
        local_cfg.table = table
        rows.append(train_one(local_cfg))
    write_csv(rows, Path(cfg.output_root) / table / "table_results.csv")
    return rows
