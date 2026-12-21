from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from obr_dg.experiments._paper_common import (
    metric_value,
    parse_cfg,
    rounded,
    run_grid,
    target_avg,
    write_manifest,
    write_table_with_log,
)
from obr_dg.experiments._paper_common import aggregate_by_method


TABLE_NAME = "table4_module_ablation"
SOURCE = "llvip"
TARGETS = "cvc,flir"
LOG_NAME = "4_log"
METHODS = (
    "source_only",
    "mcpda",
    "prediction_consistency",
    "object_relation",
    "obr_dg",
)

ABLATION_FLAGS = {
    "source_only": ("", "", "", "", ""),
    "mcpda": ("Yes", "", "", "", ""),
    "prediction_consistency": ("Yes", "Yes", "Yes", "", ""),
    "object_relation": ("Yes", "Yes", "", "Yes", ""),
    "obr_dg": ("Yes", "Yes", "", "Yes", "Yes"),
}

METHOD_MEANING = {
    "source_only": "Source Only",
    "mcpda": "MCPDA Only",
    "prediction_consistency": "MCPDA + EMA + Prediction Consistency",
    "object_relation": "MCPDA + EMA + Object Relation",
    "obr_dg": "Full OBR-DG",
}


def main() -> None:
    cfg, seeds, skip_training = parse_cfg("Table 4: Protocol A module ablation")
    raw_rows = run_grid(cfg, METHODS, SOURCE, TARGETS, TABLE_NAME, seeds, skip_training, LOG_NAME)
    rows_by_method = aggregate_by_method(raw_rows)

    table_rows = []
    for method in METHODS:
        row = rows_by_method.get(method, {"method": method})
        mcpda, ema, pred, obj_rel, bg_rel = ABLATION_FLAGS[method]
        table_rows.append(
            {
                "Method Meaning": METHOD_MEANING[method],
                "MCPDA": mcpda,
                "EMA Teacher": ema,
                "Prediction Consistency": pred,
                "Object Relation": obj_rel,
                "Background Relation": bg_rel,
                "LLVIP AP50": rounded(metric_value(row, "llvip", "AP50")),
                "CVC-14 AP50": rounded(metric_value(row, "cvc", "AP50")),
                "FLIR AP50": rounded(metric_value(row, "flir", "AP50")),
                "Target Avg": rounded(target_avg(row, ["cvc", "flir"])),
                "Seeds": row.get("n_seeds", "--"),
            }
        )

    out_dir = Path(cfg.output_root) / TABLE_NAME
    write_table_with_log(table_rows, out_dir / "manuscript_table4_module_ablation.csv", LOG_NAME)
    write_manifest(out_dir / "experiment_manifest.json", cfg, seeds, METHODS, SOURCE, TARGETS)


if __name__ == "__main__":
    main()
