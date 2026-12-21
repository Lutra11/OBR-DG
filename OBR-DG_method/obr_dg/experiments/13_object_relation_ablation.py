from pathlib import Path
import statistics
import sys
from typing import Dict, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from obr_dg.experiments._paper_common import (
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


TABLE_NAME = "object_relation_ablation"
LOG_NAME = "13_log"
SOURCE = "llvip"
TARGETS = "cvc,flir"
TARGET_LIST = ("cvc", "flir")
METHOD_SPECS = (
    ("mcpda", "No Relation", "--"),
    ("prediction_consistency", "Prediction Consistency", "Prediction logits and boxes"),
    ("feature_l1", "Feature L1", "Full-image fused feature"),
    ("object_relation", "Object Relation", "RGB/Thermal/Fusion object nodes"),
)


def _mean(values: Sequence[float]):
    return statistics.fmean(values) if values else None


def _std(values: Sequence[float]):
    return statistics.pstdev(values) if len(values) > 1 else 0.0 if values else None


def _run_one(cfg, method: str, label: str, seed: int, step: int, total: int, skip_training: bool):
    local_cfg = clone_cfg(cfg, method=method, source=SOURCE, targets=TARGETS, table=TABLE_NAME, seed=seed)
    if skip_training:
        log_run_event(LOG_NAME, f"skip step={step}/{total} method={label} seed={seed}")
        return
    from obr_dg.engine.trainer import train_one

    log_path = experiment_log_dir(LOG_NAME) / f"step{step:02d}_{label.lower().replace(' ', '_')}_seed{seed}.log"
    log_run_event(LOG_NAME, f"START step={step}/{total} method={label} seed={seed} log={log_path}")
    with tee_to_log(log_path):
        print(f"[{timestamp()}] STEP {step}/{total} START", flush=True)
        print(f"method={label} ({method})", flush=True)
        metrics = train_one(local_cfg)
        print(f"[{timestamp()}] STEP {step}/{total} DONE target_avg={metrics.get('Target Avg')} target_worst={metrics.get('Target Worst')}", flush=True)
    log_run_event(LOG_NAME, f"FINISH step={step}/{total} method={label} seed={seed}")


def _summarize(rows: Sequence[Dict[str, object]], method: str, label: str, constrained: str, seeds: Sequence[int]) -> Dict[str, object]:
    selected = [row for row in rows if row.get("method") == method and row.get("seed") in seeds]
    source_values = [metric_value(row, SOURCE, "AP50") for row in selected]
    target_avg_values = [target_avg(row, TARGET_LIST) for row in selected]
    target_worst_values = [target_worst(row, TARGET_LIST) for row in selected]
    out = {
        "Strategy": label,
        "Constrained Object": constrained,
        "LLVIP AP50 Mean": rounded(_mean([v for v in source_values if v is not None])),
        "Target Avg Mean": rounded(_mean([v for v in target_avg_values if v is not None])),
        "Target Avg Std": rounded(_std([v for v in target_avg_values if v is not None])),
        "Target Worst Mean": rounded(_mean([v for v in target_worst_values if v is not None])),
        "Seeds": ",".join(str(seed) for seed in sorted({row.get("seed") for row in selected})),
        "Finished Runs": len(selected),
    }
    for target in TARGET_LIST:
        values = [metric_value(row, target, "AP50") for row in selected]
        out[f"{dataset_label(target)} AP50 Mean"] = rounded(_mean([v for v in values if v is not None]))
    return out


def main() -> None:
    cfg, seeds, skip_training = parse_cfg("Object Relation Ablation")
    has_seed_arg = any(arg == "--seeds" or arg.startswith("--seeds=") for arg in sys.argv[1:])
    if seeds == [cfg.seed] and not has_seed_arg:
        seeds = [42, 43, 44]
    log_dir = experiment_log_dir(LOG_NAME)
    cfg = clone_cfg(cfg, output_root=str(log_dir))

    total = len(METHOD_SPECS) * len(seeds)
    step = 1
    for method, label, _ in METHOD_SPECS:
        for seed in seeds:
            _run_one(cfg, method, label, seed, step, total, skip_training)
            step += 1

    raw_rows = collect_result_rows(str(log_dir), TABLE_NAME)
    table_rows = [_summarize(raw_rows, method, label, constrained, seeds) for method, label, constrained in METHOD_SPECS]
    best = max([row for row in table_rows if isinstance(row.get("Target Avg Mean"), (int, float))], key=lambda row: row["Target Avg Mean"], default=None)
    if best:
        best["Best Target Avg"] = "Yes"
    for row in table_rows:
        row.setdefault("Best Target Avg", "")

    out_dir = log_dir / TABLE_NAME
    write_table_with_log(table_rows, out_dir / "object_relation_ablation.csv", LOG_NAME)
    write_json(
        {
            "table": TABLE_NAME,
            "source": SOURCE,
            "targets": TARGETS,
            "method_specs": [{"method": m, "label": l, "constrained": c} for m, l, c in METHOD_SPECS],
            "seeds": seeds,
            "skip_training": skip_training,
        },
        out_dir / "experiment_manifest.json",
    )


if __name__ == "__main__":
    main()
