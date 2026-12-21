from pathlib import Path
import statistics
import sys
from typing import Dict, List, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from obr_dg.experiments._paper_common import (
    canonical_dataset,
    clone_cfg,
    collect_result_rows,
    dataset_label,
    experiment_log_dir,
    log_run_event,
    metric_value,
    parse_cfg,
    rounded,
    target_avg,
    target_worst,
    tee_to_log,
    timestamp,
    write_json,
    write_table_with_log,
)


TABLE_NAME = "final_main_table"
LOG_NAME = "11_log"
PROTOCOLS = (
    ("Protocol A", "llvip", "cvc,flir", ("cvc", "flir")),
    ("Protocol B", "flir", "llvip,cvc", ("llvip", "cvc")),
)
METHOD_SPECS = (
    ("source_only", "Source Only", {}),
    ("obr_dg", "Final Method", {"lambda_rel": 0.05, "bg_eta": 0.05}),
)


def _mean(values: Sequence[float]):
    return statistics.fmean(values) if values else None


def _std(values: Sequence[float]):
    return statistics.pstdev(values) if len(values) > 1 else 0.0 if values else None


def _run_one(cfg, protocol_name: str, source: str, targets: str, method: str, label: str, updates: Dict[str, float], seed: int, step: int, total: int, skip_training: bool):
    table = f"{TABLE_NAME}/{protocol_name.lower().replace(' ', '_')}"
    local_cfg = clone_cfg(cfg, method=method, source=source, targets=targets, table=table, seed=seed, **updates)
    if skip_training:
        log_run_event(LOG_NAME, f"skip step={step}/{total} protocol={protocol_name} method={label} seed={seed}")
        return
    from obr_dg.engine.trainer import train_one

    safe_label = label.lower().replace(" ", "_")
    log_path = experiment_log_dir(LOG_NAME) / f"step{step:02d}_{protocol_name.lower().replace(' ', '_')}_{safe_label}_seed{seed}.log"
    log_run_event(LOG_NAME, f"START step={step}/{total} protocol={protocol_name} method={label} seed={seed} log={log_path}")
    with tee_to_log(log_path):
        print(f"[{timestamp()}] STEP {step}/{total} START", flush=True)
        print(f"protocol={protocol_name}", flush=True)
        print(f"method={label} ({method})", flush=True)
        print(f"source={local_cfg.source_name}", flush=True)
        print(f"targets={','.join(local_cfg.target_list)}", flush=True)
        print(f"detector={local_cfg.detector}", flush=True)
        print(f"epochs={local_cfg.epochs} progress_interval_sec={local_cfg.progress_interval_sec}", flush=True)
        print(f"lambda_rel={local_cfg.lambda_rel} bg_eta={local_cfg.bg_eta}", flush=True)
        metrics = train_one(local_cfg)
        print(f"[{timestamp()}] STEP {step}/{total} DONE target_avg={metrics.get('Target Avg')} target_worst={metrics.get('Target Worst')}", flush=True)
    log_run_event(LOG_NAME, f"FINISH step={step}/{total} protocol={protocol_name} method={label} seed={seed}")


def _selected(rows: Sequence[Dict[str, object]], source: str, method: str, seeds: Sequence[int]) -> List[Dict[str, object]]:
    return [
        row
        for row in rows
        if row.get("source") == canonical_dataset(source)
        and row.get("method") == method
        and row.get("seed") in seeds
    ]


def _summarize(rows: Sequence[Dict[str, object]], protocol: str, source: str, targets: Sequence[str], method: str, label: str, seeds: Sequence[int]) -> Dict[str, object]:
    selected = _selected(rows, source, method, seeds)
    source_values = [metric_value(row, source, "AP50") for row in selected]
    target_avg_values = [target_avg(row, targets) for row in selected]
    target_worst_values = [target_worst(row, targets) for row in selected]
    out = {
        "Protocol": protocol,
        "Source": dataset_label(source),
        "Targets": ", ".join(dataset_label(target) for target in targets),
        "Method": label,
        "Source AP50 Mean": rounded(_mean([v for v in source_values if v is not None])),
        "Target Avg Mean": rounded(_mean([v for v in target_avg_values if v is not None])),
        "Target Avg Std": rounded(_std([v for v in target_avg_values if v is not None])),
        "Target Worst Mean": rounded(_mean([v for v in target_worst_values if v is not None])),
        "Seeds": ",".join(str(seed) for seed in sorted({row.get("seed") for row in selected})),
        "Finished Runs": len(selected),
    }
    for target in targets:
        values = [metric_value(row, target, "AP50") for row in selected]
        out[f"{dataset_label(target)} AP50 Mean"] = rounded(_mean([v for v in values if v is not None]))
    return out


def main() -> None:
    cfg, seeds, skip_training = parse_cfg("Final Main Table: Source Only / Final Method")
    has_seed_arg = any(arg == "--seeds" or arg.startswith("--seeds=") for arg in sys.argv[1:])
    if seeds == [cfg.seed] and not has_seed_arg:
        seeds = [42, 43, 44]
    log_dir = experiment_log_dir(LOG_NAME)
    cfg = clone_cfg(cfg, output_root=str(log_dir))

    total = len(PROTOCOLS) * len(METHOD_SPECS) * len(seeds)
    step = 1
    for protocol_name, source, targets, _ in PROTOCOLS:
        for method, label, updates in METHOD_SPECS:
            for seed in seeds:
                _run_one(cfg, protocol_name, source, targets, method, label, updates, seed, step, total, skip_training)
                step += 1

    raw_rows = collect_result_rows(str(log_dir), TABLE_NAME)
    table_rows = []
    for protocol_name, source, _, target_tuple in PROTOCOLS:
        for method, label, _ in METHOD_SPECS:
            table_rows.append(_summarize(raw_rows, protocol_name, source, target_tuple, method, label, seeds))

    out_dir = log_dir / TABLE_NAME
    write_table_with_log(table_rows, out_dir / "final_main_table.csv", LOG_NAME)
    write_json(
        {
            "table": TABLE_NAME,
            "output_root": str(log_dir),
            "protocols": [{"name": p[0], "source": p[1], "targets": p[2]} for p in PROTOCOLS],
            "method_specs": [{"method": m, "label": l, "updates": u} for m, l, u in METHOD_SPECS],
            "seeds": seeds,
            "skip_training": skip_training,
        },
        out_dir / "experiment_manifest.json",
    )


if __name__ == "__main__":
    main()
