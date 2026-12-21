from pathlib import Path
import statistics
import sys
from typing import Dict, List, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from obr_dg.experiments._paper_common import (
    RUNS_ROOT,
    clone_cfg,
    collect_result_rows,
    canonical_dataset,
    dataset_label,
    experiment_log_dir,
    log_run_event,
    metric_value,
    parse_cfg,
    rounded,
    run_grid,
    target_avg,
    target_worst,
    write_json,
    write_table_with_log,
)


TABLE_NAME = "supplement_table_a_multiseed_stability"
LOG_NAME = "7_log"
METHODS = ("mcpda", "obr_dg")
PROTOCOLS = (
    ("Protocol A", "llvip", "cvc,flir", ("cvc", "flir")),
    ("Protocol B", "flir", "llvip,cvc", ("llvip", "cvc")),
)


def _mean(values: Sequence[float]):
    return statistics.fmean(values) if values else None


def _std(values: Sequence[float]):
    return statistics.pstdev(values) if len(values) > 1 else 0.0 if values else None


def _rows_for(rows: Sequence[Dict[str, object]], method: str, source: str, seeds: Sequence[int]) -> List[Dict[str, object]]:
    return [
        row
        for row in rows
        if row.get("method") == method and row.get("source") == canonical_dataset(source) and row.get("seed") in seeds
    ]


def _summarize(rows: Sequence[Dict[str, object]], method: str, source: str, targets: Sequence[str], seeds: Sequence[int]) -> Dict[str, object]:
    method_rows = _rows_for(rows, method, source, seeds)
    target_avg_values = [target_avg(row, targets) for row in method_rows]
    target_avg_values = [value for value in target_avg_values if value is not None]
    target_worst_values = [target_worst(row, targets) for row in method_rows]
    target_worst_values = [value for value in target_worst_values if value is not None]
    source_values = [metric_value(row, source, "AP50") for row in method_rows]
    source_values = [value for value in source_values if value is not None]
    out = {
        "Method": "MCPDA Only" if method == "mcpda" else "OBR-DG",
        "Source AP50 Mean": rounded(_mean(source_values)),
        "Target Avg Mean": rounded(_mean(target_avg_values)),
        "Target Avg Std": rounded(_std(target_avg_values)),
        "Target Worst Mean": rounded(_mean(target_worst_values)),
        "Seeds": ",".join(str(seed) for seed in sorted({row.get("seed") for row in method_rows})),
        "Finished Runs": len(method_rows),
    }
    for target in targets:
        values = [metric_value(row, target, "AP50") for row in method_rows]
        out[f"{dataset_label(target)} AP50 Mean"] = rounded(_mean([value for value in values if value is not None]))
    return out


def main() -> None:
    cfg, seeds, skip_training = parse_cfg("Supplement Table A: MCPDA and OBR-DG multi-seed stability")
    has_seed_arg = any(arg == "--seeds" or arg.startswith("--seeds=") for arg in sys.argv[1:])
    if seeds == [cfg.seed] and not has_seed_arg:
        seeds = [42, 43, 44]
    log_dir = experiment_log_dir(LOG_NAME)
    cfg = clone_cfg(cfg, output_root=str(log_dir))

    for protocol_name, source, targets, _ in PROTOCOLS:
        log_run_event(LOG_NAME, f"start {protocol_name} source={source} targets={targets} methods={METHODS} seeds={seeds}")
        run_grid(cfg, METHODS, source, targets, TABLE_NAME, seeds, skip_training, LOG_NAME)

    raw_rows = collect_result_rows(str(log_dir), TABLE_NAME)
    table_rows = []
    for protocol_name, source, targets_text, targets in PROTOCOLS:
        for method in METHODS:
            row = {
                "Protocol": protocol_name,
                "Source": dataset_label(source),
                "Targets": ", ".join(dataset_label(target) for target in targets),
            }
            row.update(_summarize(raw_rows, method, source, targets, seeds))
            table_rows.append(row)

    out_dir = log_dir / TABLE_NAME
    write_table_with_log(table_rows, out_dir / "supplement_table_a_multiseed_stability.csv", LOG_NAME)
    write_json(
        {
            "table": TABLE_NAME,
            "output_root": str(log_dir),
            "methods": METHODS,
            "protocols": [{"name": item[0], "source": item[1], "targets": item[2]} for item in PROTOCOLS],
            "seeds": seeds,
            "skip_training": skip_training,
        },
        out_dir / "experiment_manifest.json",
    )


if __name__ == "__main__":
    main()
