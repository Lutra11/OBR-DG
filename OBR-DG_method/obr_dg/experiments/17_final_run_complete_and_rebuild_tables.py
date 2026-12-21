from __future__ import annotations

import csv
import json
import math
import statistics
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from obr_dg.config.defaults import normalize_dataset_name
from obr_dg.experiments._paper_common import (
    clone_cfg,
    experiment_log_dir,
    log_run_event,
    parse_cfg,
    tee_to_log,
    timestamp,
    write_json,
    write_table_with_log,
)


TABLE_NAME = "final_main_table"
SUMMARY_NAME = "final_protocol_ab_summary"
# Reuse the original final-main folder by default so finished runs are skipped.
LOG_NAME = "11_log"

PROTOCOLS = (
    ("Protocol A", "llvip", "cvc,flir", ("cvc", "flir")),
    ("Protocol B", "flir", "llvip,cvc", ("llvip", "cvc")),
)

METHOD_SPECS = (
    ("source_only", "Source Only", {}),
    ("mcpda", "MCPDA", {}),
    ("object_relation", "Object Relation", {}),
    ("obr_dg", "Final Method", {"lambda_rel": 0.05, "bg_eta": 0.05}),
)

DATASET_LABELS = {
    "LLVIP": "LLVIP",
    "CVC-14": "CVC-14",
    "FLIR-align-3class": "Aligned-FLIR",
}


def canonical(name: str) -> str:
    return normalize_dataset_name(name)


def dlabel(name: str) -> str:
    return DATASET_LABELS.get(canonical(name), canonical(name))


def protocol_key(name: str) -> str:
    return name.lower().replace(" ", "_")


def metric_path(output_root: Path, protocol_name: str, source: str, method: str, seed: int) -> Path:
    source_name = canonical(source)
    return output_root / TABLE_NAME / protocol_key(protocol_name) / f"{method}_{source_name}_seed{seed}" / "metrics.json"


def load_json(path: Path) -> Dict[str, Any] | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def metric_value(row: Dict[str, Any], dataset: str, metric: str = "AP50") -> float | None:
    dataset_name = canonical(dataset)
    key = f"source_{metric}" if row.get("source") == dataset_name else f"{dataset_name}_{metric}"
    value = row.get(key)
    return float(value) if isinstance(value, (int, float)) and math.isfinite(float(value)) else None


def mean(values: Iterable[float | None]) -> float | None:
    vals = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    return statistics.fmean(vals) if vals else None


def std(values: Iterable[float | None]) -> float | None:
    vals = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    if not vals:
        return None
    return statistics.pstdev(vals) if len(vals) > 1 else 0.0


def rounded(value: float | None, digits: int = 3):
    if value is None or not math.isfinite(float(value)):
        return "--"
    return round(float(value), digits)


def target_avg(row: Dict[str, Any], targets: Sequence[str]) -> float | None:
    values = [metric_value(row, target, "AP50") for target in targets]
    values = [value for value in values if value is not None]
    return statistics.fmean(values) if values else None


def target_worst(row: Dict[str, Any], targets: Sequence[str]) -> float | None:
    values = [metric_value(row, target, "AP50") for target in targets]
    values = [value for value in values if value is not None]
    return min(values) if values else None


def collect_existing(output_root: Path, protocol_name: str, source: str, method: str, seeds: Sequence[int]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for seed in seeds:
        path = metric_path(output_root, protocol_name, source, method, seed)
        row = load_json(path)
        if row is not None:
            row["_metrics_path"] = str(path)
            rows.append(row)
    return rows


def run_missing(cfg, output_root: Path, seeds: Sequence[int], skip_training: bool) -> None:
    total = len(PROTOCOLS) * len(METHOD_SPECS) * len(seeds)
    step = 1
    for protocol_name, source, targets, _ in PROTOCOLS:
        for method, label, updates in METHOD_SPECS:
            for seed in seeds:
                expected = metric_path(output_root, protocol_name, source, method, seed)
                if expected.exists():
                    log_run_event(LOG_NAME, f"EXISTS step={step}/{total} protocol={protocol_name} method={label} seed={seed} path={expected}")
                    step += 1
                    continue
                if skip_training:
                    log_run_event(LOG_NAME, f"MISSING step={step}/{total} protocol={protocol_name} method={label} seed={seed} path={expected}")
                    step += 1
                    continue

                from obr_dg.engine.trainer import train_one

                local_cfg = clone_cfg(
                    cfg,
                    method=method,
                    source=source,
                    targets=targets,
                    table=f"{TABLE_NAME}/{protocol_key(protocol_name)}",
                    seed=seed,
                    **updates,
                )
                safe_label = label.lower().replace(" ", "_")
                log_path = output_root / f"step{step:02d}_{protocol_key(protocol_name)}_{safe_label}_seed{seed}.log"
                log_run_event(LOG_NAME, f"START step={step}/{total} protocol={protocol_name} method={label} seed={seed} log={log_path}")
                with tee_to_log(log_path):
                    print(f"[{timestamp()}] STEP {step}/{total} START", flush=True)
                    print(f"protocol={protocol_name}", flush=True)
                    print(f"method={label} ({method})", flush=True)
                    print(f"source={local_cfg.source_name}", flush=True)
                    print(f"targets={','.join(local_cfg.target_list)}", flush=True)
                    print(f"seed={seed}", flush=True)
                    print(f"lambda_rel={local_cfg.lambda_rel} bg_eta={local_cfg.bg_eta}", flush=True)
                    print(f"epochs={local_cfg.epochs} batch_size={local_cfg.batch_size} image_size={local_cfg.image_size}", flush=True)
                    metrics = train_one(local_cfg)
                    print(f"[{timestamp()}] STEP {step}/{total} DONE target_avg={metrics.get('Target Avg')} target_worst={metrics.get('Target Worst')}", flush=True)
                log_run_event(LOG_NAME, f"FINISH step={step}/{total} protocol={protocol_name} method={label} seed={seed}")
                step += 1


def summarize_main(output_root: Path, seeds: Sequence[int]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for protocol_name, source, _, targets in PROTOCOLS:
        for method, label, _ in METHOD_SPECS:
            selected = collect_existing(output_root, protocol_name, source, method, seeds)
            source_values = [metric_value(row, source, "AP50") for row in selected]
            target_avg_values = [target_avg(row, targets) for row in selected]
            target_worst_values = [target_worst(row, targets) for row in selected]
            out: Dict[str, Any] = {
                "Protocol": protocol_name,
                "Source": dlabel(source),
                "Targets": ", ".join(dlabel(target) for target in targets),
                "Method": label,
                "Source AP50 Mean": rounded(mean(source_values)),
                "Target Avg Mean": rounded(mean(target_avg_values)),
                "Target Avg Std": rounded(std(target_avg_values)),
                "Target Worst Mean": rounded(mean(target_worst_values)),
                "Seeds": ",".join(str(row.get("seed")) for row in selected if row.get("seed") is not None),
                "Expected Seeds": ",".join(str(seed) for seed in seeds),
                "Finished Runs": len(selected),
            }
            for target in targets:
                values = [metric_value(row, target, "AP50") for row in selected]
                out[f"{dlabel(target)} AP50 Mean"] = rounded(mean(values))
            rows.append(out)
    return rows


def to_float(value: Any) -> float | None:
    try:
        value = float(value)
    except Exception:
        return None
    return value if math.isfinite(value) else None


def row_for(rows: Sequence[Dict[str, Any]], protocol: str, method: str) -> Dict[str, Any]:
    for row in rows:
        if row.get("Protocol") == protocol and row.get("Method") == method:
            return row
    return {}


def summarize_protocols(main_rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out_rows = []
    for _, label, _ in METHOD_SPECS:
        a = row_for(main_rows, "Protocol A", label)
        b = row_for(main_rows, "Protocol B", label)
        a_avg = to_float(a.get("Target Avg Mean"))
        b_avg = to_float(b.get("Target Avg Mean"))
        a_worst = to_float(a.get("Target Worst Mean"))
        b_worst = to_float(b.get("Target Worst Mean"))
        avg_values = [value for value in [a_avg, b_avg] if value is not None]
        worst_values = [value for value in [a_worst, b_worst] if value is not None]
        out_rows.append(
            {
                "Method": label,
                "A Target Avg Mean": rounded(a_avg),
                "A Target Avg Std": a.get("Target Avg Std", "--"),
                "B Target Avg Mean": rounded(b_avg),
                "B Target Avg Std": b.get("Target Avg Std", "--"),
                "Two-protocol Avg": rounded(statistics.fmean(avg_values) if avg_values else None),
                "Two-protocol Worst": rounded(min(worst_values) if worst_values else None),
                "A Finished Runs": a.get("Finished Runs", 0),
                "B Finished Runs": b.get("Finished Runs", 0),
            }
        )
    valid = [row for row in out_rows if isinstance(row.get("Two-protocol Avg"), (int, float))]
    best = max(valid, key=lambda row: row["Two-protocol Avg"], default=None)
    for row in out_rows:
        row["Best Two-protocol Avg"] = "Yes" if row is best else ""
    return out_rows


def write_claims_note(path: Path) -> None:
    text = """# Recommended manuscript claim after final experiments

Use conservative claims unless Final Method is clearly better than MCPDA in both protocols.

Suggested wording:

> The proposed framework improves cross-domain robustness through modality-conditioned pseudo-domain augmentation and object-background relational regularization. The additional modules are used only during training, so the deployed detector keeps the same parameter count and GFLOPs as the source-only model.

Avoid:

> OBR-DG achieves state-of-the-art performance and consistently outperforms all baselines.

Recommended emphasis:

1. Robustness under source-only RGB-T domain generalization.
2. Training-only regularization with zero inference-parameter overhead.
3. Transparent ablation showing MCPDA as the main contributor and OBRC as a structural auxiliary constraint.
"""
    path.write_text(text, encoding="utf-8")


def main() -> None:
    cfg, seeds, skip_training = parse_cfg("Run missing final OBR-DG experiments and rebuild final tables")
    has_seed_arg = any(arg == "--seeds" or arg.startswith("--seeds=") for arg in sys.argv[1:])
    if seeds == [cfg.seed] and not has_seed_arg:
        seeds = [42, 43, 44]

    output_root = experiment_log_dir(LOG_NAME)
    cfg = clone_cfg(cfg, output_root=str(output_root))

    run_missing(cfg, output_root, seeds, skip_training)

    main_rows = summarize_main(output_root, seeds)
    summary_rows = summarize_protocols(main_rows)

    main_dir = output_root / TABLE_NAME
    summary_dir = output_root / SUMMARY_NAME
    write_table_with_log(main_rows, main_dir / "final_main_table_rebuilt.csv", LOG_NAME)
    write_table_with_log(summary_rows, summary_dir / "final_protocol_ab_summary_rebuilt.csv", LOG_NAME)
    write_claims_note(output_root / "recommended_manuscript_claim.md")
    write_json(
        {
            "table": TABLE_NAME,
            "summary": SUMMARY_NAME,
            "output_root": str(output_root),
            "protocols": [{"name": p[0], "source": p[1], "targets": p[2]} for p in PROTOCOLS],
            "methods": [{"method": m, "label": l, "updates": u} for m, l, u in METHOD_SPECS],
            "seeds": seeds,
            "skip_training": skip_training,
            "cfg": asdict(cfg),
        },
        output_root / "experiment_manifest.json",
    )

    print(f"Final main table: {main_dir / 'final_main_table_rebuilt.csv'}")
    print(f"Protocol summary: {summary_dir / 'final_protocol_ab_summary_rebuilt.csv'}")
    print(f"Claim note: {output_root / 'recommended_manuscript_claim.md'}")


if __name__ == "__main__":
    main()
