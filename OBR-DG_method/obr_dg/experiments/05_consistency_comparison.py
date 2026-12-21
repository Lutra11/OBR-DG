from pathlib import Path
import sys
from typing import Optional

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from obr_dg.experiments._paper_common import (
    aggregate_by_method,
    metric_value,
    parse_cfg,
    rounded,
    run_grid,
    target_avg,
    write_manifest,
    write_table_with_log,
)


TABLE_NAME = "table5_consistency_comparison"
SOURCE = "llvip"
TARGETS = "cvc,flir"
LOG_NAME = "5_log"
TRAIN_METHODS = (
    "source_only",
    "mcpda",
    "prediction_consistency",
    "feature_l1",
    "direct_rgbt",
    "full_gram",
    "object_relation",
    "obr_dg",
)

DISPLAY_ROWS = (
    ("mcpda", "No Consistency", "--"),
    ("prediction_consistency", "Output Prediction Consistency", "Classification + Box"),
    ("feature_l1", "Full-image Feature L1", "Fused FPN Feature"),
    ("direct_rgbt", "RGB-T Direct Feature Alignment", "RGB/T Branch Features"),
    ("full_gram", "Full-image Gram Relation", "Whole-image Feature Relation"),
    ("object_relation", "Object Cross-modal Relation", "RGB/T/Fusion Object Nodes"),
    ("obr_dg", "Object-Background Relation", "Six-node Local Relation Graph"),
)


def _source_drop(source_only_row, method_row) -> Optional[float]:
    baseline = metric_value(source_only_row, SOURCE, "AP50")
    value = metric_value(method_row, SOURCE, "AP50")
    if baseline is None or value is None:
        return None
    return value - baseline


def main() -> None:
    cfg, seeds, skip_training = parse_cfg("Table 5: consistency strategy comparison under Protocol A")
    raw_rows = run_grid(cfg, TRAIN_METHODS, SOURCE, TARGETS, TABLE_NAME, seeds, skip_training, LOG_NAME)
    rows_by_method = aggregate_by_method(raw_rows)
    source_only = rows_by_method.get("source_only", {"method": "source_only"})

    table_rows = []
    for method, consistency_name, constrained_object in DISPLAY_ROWS:
        row = rows_by_method.get(method, {"method": method})
        table_rows.append(
            {
                "Consistency Strategy": consistency_name,
                "Constrained Object": constrained_object,
                "LLVIP AP50": rounded(metric_value(row, "llvip", "AP50")),
                "CVC-14 AP50": rounded(metric_value(row, "cvc", "AP50")),
                "FLIR AP50": rounded(metric_value(row, "flir", "AP50")),
                "Target Avg": rounded(target_avg(row, ["cvc", "flir"])),
                "Source Drop": rounded(_source_drop(source_only, row)),
                "Seeds": row.get("n_seeds", "--"),
            }
        )

    out_dir = Path(cfg.output_root) / TABLE_NAME
    write_table_with_log(table_rows, out_dir / "manuscript_table5_consistency_comparison.csv", LOG_NAME)
    write_manifest(out_dir / "experiment_manifest.json", cfg, seeds, TRAIN_METHODS, SOURCE, TARGETS)


if __name__ == "__main__":
    main()
