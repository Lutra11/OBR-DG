import argparse
import contextlib
import csv
import math
import statistics
import sys
import traceback
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from obr_dg.config.defaults import ExperimentConfig, normalize_dataset_name
from obr_dg.utils.io import collect_result_rows, write_json


MAIN_METHODS: Tuple[str, ...] = (
    "source_only",
    "augmix",
    "mixstyle",
    "obr_dg",
)

SUMMARY_METHODS: Tuple[str, ...] = (
    "source_only",
    "augmix",
    "mixstyle",
    "obr_dg",
)

METHOD_LABELS = {
    "rgb_only": "RGB Only",
    "thermal_only": "Thermal Only",
    "source_only": "ICAFusion Source Only",
    "augmix": "AugMix",
    "mixstyle": "MixStyle",
    "modality_dropout": "Modality Dropout",
    "mcpda": "MCPDA Only",
    "mcpda_rgb_only": "RGB-only Shift",
    "mcpda_thermal_only": "Thermal-only Shift",
    "mcpda_shared": "Joint Shared Shift",
    "prediction_consistency": "Output Prediction Consistency",
    "feature_l1": "Full-image Feature L1",
    "direct_rgbt": "RGB-T Direct Feature Alignment",
    "full_gram": "Full-image Gram Relation",
    "object_relation": "Object Cross-modal Relation",
    "relation_rgb_t_object": "RGB-T Object Relation",
    "relation_rgb_t_f_object": "RGB-T-F Object Relation",
    "relation_object_background": "Object-Background Relation",
    "obr_dg": "OBR-DG",
    "obr_dg_no_ema": "OBR-DG w/o EMA",
    "obr_dg_no_object": "OBR-DG w/o Object Edges",
    "obr_dg_no_background": "OBR-DG w/o Background Edges",
}

DATASET_LABELS = {
    "LLVIP": "LLVIP",
    "CVC-14": "CVC-14",
    "FLIR-align-3class": "Aligned-FLIR",
}

RUNS_ROOT = Path(__file__).resolve().parents[1] / "runs"


class TeeStream:
    def __init__(self, *streams) -> None:
        self.streams = streams

    def write(self, data: str) -> int:
        for stream in self.streams:
            stream.write(data)
            stream.flush()
        return len(data)

    def flush(self) -> None:
        for stream in self.streams:
            stream.flush()


def build_parser(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    defaults = asdict(ExperimentConfig())
    for field_name, default in defaults.items():
        parser.add_argument("--" + field_name.replace("_", "-"), type=type(default), default=default)
    parser.add_argument(
        "--seeds",
        default=str(defaults["seed"]),
        help="Comma-separated random seeds. The manuscript table uses the mean over finished seeds.",
    )
    parser.add_argument(
        "--skip-training",
        action="store_true",
        help="Only aggregate existing metrics.json files for this table.",
    )
    return parser


def parse_cfg(description: str, argv: Optional[Sequence[str]] = None) -> Tuple[ExperimentConfig, List[int], bool]:
    parser = build_parser(description)
    args, _ = parser.parse_known_args(argv)
    cfg_fields = asdict(ExperimentConfig()).keys()
    cfg = ExperimentConfig(**{field: getattr(args, field) for field in cfg_fields})
    seeds = [int(item.strip()) for item in args.seeds.split(",") if item.strip()]
    return cfg, seeds or [cfg.seed], bool(args.skip_training)


def clone_cfg(cfg: ExperimentConfig, **updates) -> ExperimentConfig:
    data = asdict(cfg)
    data.update(updates)
    return ExperimentConfig(**data)


def experiment_log_dir(log_name: str) -> Path:
    path = RUNS_ROOT / log_name
    path.mkdir(parents=True, exist_ok=True)
    return path


def timestamp() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def log_run_event(log_name: str, message: str) -> Path:
    log_dir = experiment_log_dir(log_name)
    path = log_dir / "run.log"
    line = f"[{timestamp()}] {message}"
    print(line, flush=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(f"{line}\n")
    return path


@contextlib.contextmanager
def tee_to_log(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(f"\n[{timestamp()}] start {path.name}\n")
        f.flush()
        original_stdout, original_stderr = sys.stdout, sys.stderr
        with contextlib.redirect_stdout(TeeStream(original_stdout, f)), contextlib.redirect_stderr(TeeStream(original_stderr, f)):
            try:
                yield
            except Exception:
                traceback.print_exc()
                raise
            finally:
                f.write(f"[{timestamp()}] end {path.name}\n")
                f.flush()


def compact_metrics(row: Dict[str, object]) -> str:
    keys = ["source_AP50", "source_AP50:95", "Target Avg", "Target Worst", "train_seconds"]
    parts = []
    for key in keys:
        value = row.get(key)
        if isinstance(value, (int, float)) and math.isfinite(float(value)):
            parts.append(f"{key}={float(value):.4f}")
    return " ".join(parts) if parts else "no numeric metrics"


def run_grid(
    cfg: ExperimentConfig,
    methods: Sequence[str],
    source: str,
    targets: str,
    table: str,
    seeds: Sequence[int],
    skip_training: bool = False,
    log_name: Optional[str] = None,
) -> List[Dict[str, object]]:
    if log_name:
        log_run_event(
            log_name,
            f"table={table} source={canonical_dataset(source)} targets={targets} seeds={list(seeds)} skip_training={skip_training}",
        )
    if not skip_training:
        from obr_dg.engine.trainer import train_one

        total_steps = len(seeds) * len(methods)
        step = 1
        for seed in seeds:
            for method in methods:
                local_cfg = clone_cfg(cfg, method=method, source=source, targets=targets, table=table, seed=seed)
                if log_name:
                    log_path = experiment_log_dir(log_name) / f"step{step:02d}_seed{seed}_{method}.log"
                    log_run_event(log_name, f"START step={step}/{total_steps} method={method} seed={seed} log={log_path}")
                    with tee_to_log(log_path):
                        print(f"[{timestamp()}] STEP {step}/{total_steps} START", flush=True)
                        print(f"method={method}", flush=True)
                        print(f"seed={seed}", flush=True)
                        print(f"source={local_cfg.source_name}", flush=True)
                        print(f"targets={','.join(local_cfg.target_list)}", flush=True)
                        print(f"dataset_root={local_cfg.dataset_root}", flush=True)
                        print(f"output_root={local_cfg.output_root}", flush=True)
                        print(
                            f"epochs={local_cfg.epochs} batch_size={local_cfg.batch_size} image_size={local_cfg.image_size} "
                            f"lr={local_cfg.lr} device={local_cfg.device} detector={local_cfg.detector} "
                            f"progress_interval_sec={local_cfg.progress_interval_sec}",
                            flush=True,
                        )
                        metrics = train_one(local_cfg)
                        print(f"[{timestamp()}] STEP {step}/{total_steps} DONE {compact_metrics(metrics)}", flush=True)
                    log_run_event(log_name, f"FINISH step={step}/{total_steps} method={method} seed={seed}")
                else:
                    train_one(local_cfg)
                step += 1
    elif log_name:
        log_run_event(log_name, "skip training; aggregate existing metrics only")

    rows = collect_result_rows(cfg.output_root, table)
    if log_name:
        log_run_event(log_name, f"collected {len(rows)} metrics rows from {Path(cfg.output_root) / table}")
    return rows


def canonical_dataset(name: str) -> str:
    return normalize_dataset_name(name)


def dataset_label(name: str) -> str:
    return DATASET_LABELS.get(canonical_dataset(name), canonical_dataset(name))


def method_label(method: str) -> str:
    return METHOD_LABELS.get(method, method)


def _numeric_values(rows: Iterable[Dict[str, object]], key: str) -> List[float]:
    values = []
    for row in rows:
        value = row.get(key)
        if isinstance(value, (int, float)) and math.isfinite(float(value)):
            values.append(float(value))
    return values


def aggregate_by_method(rows: Sequence[Dict[str, object]]) -> Dict[str, Dict[str, object]]:
    grouped: Dict[str, List[Dict[str, object]]] = {}
    for row in rows:
        method = str(row.get("method", ""))
        if method:
            grouped.setdefault(method, []).append(row)

    aggregated: Dict[str, Dict[str, object]] = {}
    all_keys = sorted({key for row in rows for key in row.keys()})
    for method, method_rows in grouped.items():
        out: Dict[str, object] = {"method": method, "n_seeds": len({row.get("seed") for row in method_rows})}
        for key in all_keys:
            values = _numeric_values(method_rows, key)
            if values:
                out[key] = statistics.fmean(values)
                if len(values) > 1:
                    out[f"{key}_std"] = statistics.pstdev(values)
            elif key in method_rows[0]:
                out[key] = method_rows[0][key]
        aggregated[method] = out
    return aggregated


def metric_value(row: Dict[str, object], dataset: str, metric: str) -> Optional[float]:
    canonical = canonical_dataset(dataset)
    if row.get("source") == canonical:
        key = f"source_{metric}"
    else:
        key = f"{canonical}_{metric}"
    value = row.get(key)
    return float(value) if isinstance(value, (int, float)) else None


def rounded(value: Optional[float], digits: int = 3):
    if value is None or not math.isfinite(float(value)):
        return "--"
    return round(float(value), digits)


def target_avg(row: Dict[str, object], targets: Sequence[str]) -> Optional[float]:
    values = [metric_value(row, target, "AP50") for target in targets]
    values = [value for value in values if value is not None]
    if not values:
        return None
    return statistics.fmean(values)


def target_worst(row: Dict[str, object], targets: Sequence[str]) -> Optional[float]:
    values = [metric_value(row, target, "AP50") for target in targets]
    values = [value for value in values if value is not None]
    if not values:
        return None
    return min(values)


def main_protocol_table(
    rows: Sequence[Dict[str, object]],
    methods: Sequence[str],
    source: str,
    targets: Sequence[str],
) -> List[Dict[str, object]]:
    aggregated = aggregate_by_method(rows)
    source_label = dataset_label(source)
    target_labels = [dataset_label(target) for target in targets]
    table_rows: List[Dict[str, object]] = []
    for method in methods:
        row = aggregated.get(method, {"method": method})
        out = {
            "Method": method_label(method),
            "Target Used In Training": "No",
            f"{source_label} AP50": rounded(metric_value(row, source, "AP50")),
            f"{source_label} AP50:95": rounded(metric_value(row, source, "AP50:95")),
        }
        for target, label in zip(targets, target_labels):
            out[f"{label} AP50"] = rounded(metric_value(row, target, "AP50"))
            out[f"{label} AP50:95"] = rounded(metric_value(row, target, "AP50:95"))
        out["Target Avg"] = rounded(target_avg(row, targets))
        out["Target Worst"] = rounded(target_worst(row, targets))
        out["Seeds"] = row.get("n_seeds", "--")
        table_rows.append(out)
    return table_rows


def write_table(rows: List[Dict[str, object]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8-sig")
        return
    keys = list(rows[0].keys())
    for row in rows[1:]:
        for key in row.keys():
            if key not in keys:
                keys.append(key)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
 

def write_table_with_log(rows: List[Dict[str, object]], path: Path, log_name: str) -> None:
    write_table(rows, path)
    log_run_event(log_name, f"wrote table rows={len(rows)} path={path}")


def write_manifest(path: Path, cfg: ExperimentConfig, seeds: Sequence[int], methods: Sequence[str], source: str, targets: str) -> None:
    write_json(
        {
            "cfg": asdict(cfg),
            "seeds": list(seeds),
            "methods": list(methods),
            "source": canonical_dataset(source),
            "targets": [canonical_dataset(item.strip()) for item in targets.split(",") if item.strip()],
        },
        path,
    )


def read_csv_rows(path: Path) -> List[Dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))
