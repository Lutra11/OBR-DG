from pathlib import Path
import statistics
import sys
from typing import Dict, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from obr_dg.experiments._paper_common import clone_cfg, collect_result_rows, metric_value, parse_cfg, rounded, run_grid, target_avg, target_worst
from obr_dg.experiments._v4_common import PROTOCOLS, RUNS_ROOT, write_csv, write_json


LOG_NAME = "22_log"
TABLE_NAME = "interaction_ablation"
METHODS = ("source_only", "mcpda", "object_relation", "obr_dg_no_ema", "obr_dg_no_object", "obr_dg_no_background", "obr_dg")
LABELS = {
    "source_only": "Source Only",
    "mcpda": "MCPDA",
    "object_relation": "Object Relation",
    "obr_dg_no_ema": "OBR-DG w/o EMA",
    "obr_dg_no_object": "OBR-DG w/o Object Edges",
    "obr_dg_no_background": "OBR-DG w/o Background Edges",
    "obr_dg": "OBR-DG",
}


def mean(values: Sequence[float]):
    return statistics.fmean(values) if values else None


def summarize(rows: Sequence[Dict[str, object]], method: str) -> Dict[str, object]:
    protocol_means = []
    source_values = []
    worst_values = []
    finished = 0
    for _, source, targets in PROTOCOLS:
        selected = [row for row in rows if row.get("method") == method and row.get("source") == ("LLVIP" if source == "llvip" else "FLIR-align-3class")]
        local_avg = [target_avg(row, targets) for row in selected]
        local_avg = [value for value in local_avg if value is not None]
        if local_avg:
            protocol_means.append(mean(local_avg))
        source_values.extend(value for value in (metric_value(row, source, "AP50") for row in selected) if value is not None)
        worst_values.extend(value for value in (target_worst(row, targets) for row in selected) if value is not None)
        finished += len(selected)
    return {
        "Configuration": LABELS[method],
        "MCPDA": "No" if method == "source_only" else "Yes",
        "EMA Teacher": "No" if method in {"source_only", "mcpda", "obr_dg_no_ema"} else "Yes",
        "Object Edges": "Yes" if method in {"object_relation", "obr_dg", "obr_dg_no_ema", "obr_dg_no_background"} else "No",
        "Background Edges": "Yes" if method in {"obr_dg", "obr_dg_no_ema", "obr_dg_no_object"} else "No",
        "Two-Protocol Target Avg": rounded(mean(protocol_means)),
        "Source AP50 Mean": rounded(mean(source_values)),
        "Worst Target Mean": rounded(mean(worst_values)),
        "Finished Runs": finished,
    }


def main() -> None:
    cfg, seeds, skip_training = parse_cfg("V4 Table 11: full interaction ablation")
    log_dir = RUNS_ROOT / LOG_NAME
    cfg = clone_cfg(cfg, output_root=str(log_dir), lambda_rel=0.05, bg_eta=0.05)
    for protocol, source, targets in PROTOCOLS:
        run_grid(
            cfg,
            METHODS,
            source,
            ",".join(targets),
            f"{TABLE_NAME}/{protocol.lower().replace(' ', '_')}",
            seeds,
            skip_training,
            LOG_NAME,
        )
    rows = collect_result_rows(str(log_dir), TABLE_NAME)
    table_rows = [summarize(rows, method) for method in METHODS]
    out_dir = log_dir / TABLE_NAME
    write_csv(table_rows, out_dir / "table11_interaction_ablation.csv")
    write_json(
        {"table": 11, "methods": list(METHODS), "seeds": seeds, "skip_training": skip_training},
        out_dir / "experiment_manifest.json",
    )


if __name__ == "__main__":
    main()
