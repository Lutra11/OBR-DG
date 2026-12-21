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


TABLE_NAME = "supplement_table_c_bg_eta_ablation"
LOG_NAME = "9_log"
SOURCE = "llvip"
TARGETS = "cvc,flir"
TARGET_LIST = ("cvc", "flir")
METHOD = "obr_dg"
BG_ETA_VALUES = (0.0, 0.05, 0.1, 0.25)


def _tag(value: float) -> str:
    return str(value).replace(".", "p")


def _mean(values: Sequence[float]):
    return statistics.fmean(values) if values else None


def _std(values: Sequence[float]):
    return statistics.pstdev(values) if len(values) > 1 else 0.0 if values else None


def _run_one(cfg, bg_eta: float, seed: int, step: int, total: int, skip_training: bool) -> None:
    table = f"{TABLE_NAME}/bg_eta_{_tag(bg_eta)}"
    local_cfg = clone_cfg(cfg, method=METHOD, source=SOURCE, targets=TARGETS, table=table, seed=seed, bg_eta=bg_eta)
    if skip_training:
        log_run_event(LOG_NAME, f"skip step={step}/{total} bg_eta={bg_eta} seed={seed}")
        return
    from obr_dg.engine.trainer import train_one

    log_path = experiment_log_dir(LOG_NAME) / f"step{step:02d}_bg_eta_{_tag(bg_eta)}_seed{seed}.log"
    log_run_event(LOG_NAME, f"START step={step}/{total} bg_eta={bg_eta} seed={seed} log={log_path}")
    with tee_to_log(log_path):
        print(f"[{timestamp()}] STEP {step}/{total} START", flush=True)
        print(f"method={METHOD}", flush=True)
        print(f"source={local_cfg.source_name}", flush=True)
        print(f"targets={','.join(local_cfg.target_list)}", flush=True)
        print(f"bg_eta={bg_eta}", flush=True)
        print(f"lambda_rel={local_cfg.lambda_rel}", flush=True)
        print(f"seed={seed}", flush=True)
        metrics = train_one(local_cfg)
        print(f"[{timestamp()}] STEP {step}/{total} DONE target_avg={metrics.get('Target Avg')} target_worst={metrics.get('Target Worst')}", flush=True)
    log_run_event(LOG_NAME, f"FINISH step={step}/{total} bg_eta={bg_eta} seed={seed}")


def _summarize(rows: Sequence[Dict[str, object]], bg_eta: float, seeds: Sequence[int]) -> Dict[str, object]:
    tag = f"bg_eta_{_tag(bg_eta)}"
    selected = [row for row in rows if f"\\{tag}\\" in str(row.get("checkpoint", "")) or f"/{tag}/" in str(row.get("checkpoint", ""))]
    selected = [row for row in selected if row.get("seed") in seeds]
    target_avg_values = [target_avg(row, TARGET_LIST) for row in selected]
    target_avg_values = [value for value in target_avg_values if value is not None]
    target_worst_values = [target_worst(row, TARGET_LIST) for row in selected]
    target_worst_values = [value for value in target_worst_values if value is not None]
    source_values = [metric_value(row, SOURCE, "AP50") for row in selected]
    source_values = [value for value in source_values if value is not None]
    cvc_values = [metric_value(row, "cvc", "AP50") for row in selected]
    flir_values = [metric_value(row, "flir", "AP50") for row in selected]
    return {
        "bg_eta": bg_eta,
        "Source": "LLVIP",
        "Targets": "CVC-14, Aligned-FLIR",
        "Method": "OBR-DG",
        "LLVIP AP50 Mean": rounded(_mean(source_values)),
        "CVC-14 AP50 Mean": rounded(_mean([value for value in cvc_values if value is not None])),
        "Aligned-FLIR AP50 Mean": rounded(_mean([value for value in flir_values if value is not None])),
        "Target Avg Mean": rounded(_mean(target_avg_values)),
        "Target Avg Std": rounded(_std(target_avg_values)),
        "Target Worst Mean": rounded(_mean(target_worst_values)),
        "Seeds": ",".join(str(seed) for seed in sorted({row.get("seed") for row in selected})),
        "Finished Runs": len(selected),
    }


def main() -> None:
    cfg, seeds, skip_training = parse_cfg("Supplement Table C: background relation weight bg_eta ablation")
    log_dir = experiment_log_dir(LOG_NAME)
    cfg = clone_cfg(cfg, output_root=str(log_dir))

    total = len(BG_ETA_VALUES) * len(seeds)
    step = 1
    for bg_eta in BG_ETA_VALUES:
        for seed in seeds:
            _run_one(cfg, bg_eta, seed, step, total, skip_training)
            step += 1

    raw_rows = collect_result_rows(str(log_dir), TABLE_NAME)
    table_rows = [_summarize(raw_rows, value, seeds) for value in BG_ETA_VALUES]
    best = max(
        [row for row in table_rows if isinstance(row.get("Target Avg Mean"), (int, float))],
        key=lambda row: row["Target Avg Mean"],
        default=None,
    )
    if best:
        best["Best Target Avg"] = "Yes"
    for row in table_rows:
        row.setdefault("Best Target Avg", "")

    out_dir = log_dir / TABLE_NAME
    write_table_with_log(table_rows, out_dir / "supplement_table_c_bg_eta_ablation.csv", LOG_NAME)
    write_json(
        {
            "table": TABLE_NAME,
            "output_root": str(log_dir),
            "source": SOURCE,
            "targets": TARGETS,
            "method": METHOD,
            "bg_eta_values": BG_ETA_VALUES,
            "seeds": seeds,
            "skip_training": skip_training,
        },
        out_dir / "experiment_manifest.json",
    )


if __name__ == "__main__":
    main()
