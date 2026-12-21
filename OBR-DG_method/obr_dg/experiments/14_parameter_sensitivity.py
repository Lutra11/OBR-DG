import argparse
from pathlib import Path
import statistics
import sys
from typing import Dict, Sequence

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


TABLE_NAME = "parameter_sensitivity"
LOG_NAME = "14_log"
LAMBDA_VALUES = (0.02, 0.05, 0.1, 0.2)
PROTOCOLS = {
    "a": ("Protocol A", "llvip", "cvc,flir", ("cvc", "flir")),
    "b": ("Protocol B", "flir", "llvip,cvc", ("llvip", "cvc")),
}


def parse_extra_args():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--sensitivity-protocol", choices=["a", "b", "all"], default="all")
    return parser.parse_known_args()[0]


def _tag(value: float) -> str:
    return str(value).replace(".", "p")


def _mean(values: Sequence[float]):
    return statistics.fmean(values) if values else None


def _std(values: Sequence[float]):
    return statistics.pstdev(values) if len(values) > 1 else 0.0 if values else None


def _run_one(cfg, protocol_name: str, source: str, targets: str, lambda_rel: float, seed: int, step: int, total: int, skip_training: bool):
    table = f"{TABLE_NAME}/{protocol_name.lower().replace(' ', '_')}/lambda_rel_{_tag(lambda_rel)}"
    local_cfg = clone_cfg(cfg, method="obr_dg", source=source, targets=targets, table=table, seed=seed, lambda_rel=lambda_rel, bg_eta=0.05)
    if skip_training:
        log_run_event(LOG_NAME, f"skip step={step}/{total} protocol={protocol_name} lambda_rel={lambda_rel} seed={seed}")
        return
    from obr_dg.engine.trainer import train_one

    log_path = experiment_log_dir(LOG_NAME) / f"step{step:02d}_{protocol_name.lower().replace(' ', '_')}_lambda_rel_{_tag(lambda_rel)}_seed{seed}.log"
    log_run_event(LOG_NAME, f"START step={step}/{total} protocol={protocol_name} lambda_rel={lambda_rel} seed={seed} log={log_path}")
    with tee_to_log(log_path):
        print(f"[{timestamp()}] STEP {step}/{total} START", flush=True)
        print(f"protocol={protocol_name}", flush=True)
        print(f"lambda_rel={lambda_rel} bg_eta=0.05", flush=True)
        metrics = train_one(local_cfg)
        print(f"[{timestamp()}] STEP {step}/{total} DONE target_avg={metrics.get('Target Avg')} target_worst={metrics.get('Target Worst')}", flush=True)
    log_run_event(LOG_NAME, f"FINISH step={step}/{total} protocol={protocol_name} lambda_rel={lambda_rel} seed={seed}")


def _selected(rows: Sequence[Dict[str, object]], source: str, lambda_rel: float, seeds: Sequence[int]) -> Sequence[Dict[str, object]]:
    tag = f"lambda_rel_{_tag(lambda_rel)}"
    return [
        row
        for row in rows
        if row.get("source") == canonical_dataset(source)
        and row.get("seed") in seeds
        and (f"\\{tag}\\" in str(row.get("checkpoint", "")) or f"/{tag}/" in str(row.get("checkpoint", "")))
    ]


def _summarize(rows, protocol_name: str, source: str, targets: Sequence[str], lambda_rel: float, seeds: Sequence[int]) -> Dict[str, object]:
    selected = _selected(rows, source, lambda_rel, seeds)
    target_avg_values = [target_avg(row, targets) for row in selected]
    target_worst_values = [target_worst(row, targets) for row in selected]
    out = {
        "Protocol": protocol_name,
        "lambda_rel": lambda_rel,
        "bg_eta": 0.05,
        "Source": dataset_label(source),
        "Targets": ", ".join(dataset_label(target) for target in targets),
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
    cfg, seeds, skip_training = parse_cfg("Parameter Sensitivity for lambda_rel")
    extra = parse_extra_args()
    protocol_keys = ["a", "b"] if extra.sensitivity_protocol == "all" else [extra.sensitivity_protocol]
    log_dir = experiment_log_dir(LOG_NAME)
    cfg = clone_cfg(cfg, output_root=str(log_dir))

    total = len(protocol_keys) * len(LAMBDA_VALUES) * len(seeds)
    step = 1
    for key in protocol_keys:
        protocol_name, source, targets, _ = PROTOCOLS[key]
        for lambda_rel in LAMBDA_VALUES:
            for seed in seeds:
                _run_one(cfg, protocol_name, source, targets, lambda_rel, seed, step, total, skip_training)
                step += 1

    raw_rows = collect_result_rows(str(log_dir), TABLE_NAME)
    table_rows = []
    for key in protocol_keys:
        protocol_name, source, _, target_tuple = PROTOCOLS[key]
        for lambda_rel in LAMBDA_VALUES:
            table_rows.append(_summarize(raw_rows, protocol_name, source, target_tuple, lambda_rel, seeds))

    out_dir = log_dir / TABLE_NAME
    write_table_with_log(table_rows, out_dir / "parameter_sensitivity.csv", LOG_NAME)
    write_json(
        {
            "table": TABLE_NAME,
            "protocols": protocol_keys,
            "lambda_rel_values": LAMBDA_VALUES,
            "bg_eta": 0.05,
            "seeds": seeds,
            "skip_training": skip_training,
        },
        out_dir / "experiment_manifest.json",
    )


if __name__ == "__main__":
    main()
