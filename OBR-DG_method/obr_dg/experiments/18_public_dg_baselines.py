import argparse
from pathlib import Path
import sys
from typing import Dict, List, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from obr_dg.experiments._paper_common import clone_cfg, collect_result_rows, parse_cfg, run_grid
from obr_dg.experiments._v4_common import PROTOCOLS, RUNS_ROOT, canonical, display, mean, numeric, read_external_results, write_csv, write_json


LOG_NAME = "18_log"
TABLE_NAME = "public_dg_baselines"
INTEGRATED_METHODS = ("source_only", "augmix", "mixstyle", "modality_dropout", "feature_l1", "obr_dg")
EXTERNAL_METHODS = ("swad", "l2a_ot", "single_dgod", "divalign")
ALL_METHODS = INTEGRATED_METHODS[:-1] + EXTERNAL_METHODS + ("obr_dg",)
LABELS = {
    "source_only": "Source Only",
    "augmix": "AugMix",
    "mixstyle": "MixStyle",
    "swad": "SWAD",
    "l2a_ot": "L2A-OT",
    "single_dgod": "Single-DGOD",
    "divalign": "DivAlign",
    "modality_dropout": "Modality Dropout",
    "feature_l1": "Feature L1",
    "obr_dg": "OBR-DG",
}


def parse_extra_args():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--methods", default=",".join(INTEGRATED_METHODS))
    return parser.parse_known_args()[0]


def select(rows: Sequence[Dict[str, object]], method: str, source: str) -> List[Dict[str, object]]:
    return [row for row in rows if row.get("method") == method and canonical(str(row.get("source", ""))) == canonical(source)]


def summarize_method(rows: Sequence[Dict[str, object]], method: str) -> Dict[str, object]:
    protocol_values = {}
    target_values: List[float] = []
    ap5095_values: List[float] = []
    for protocol_name, source, targets in PROTOCOLS:
        selected = select(rows, method, source)
        values = [numeric(row, "Target Avg") for row in selected]
        protocol_values[protocol_name] = mean(values)
        for row in selected:
            for target in targets:
                value = numeric(row, f"{canonical(target)}_AP50")
                if value is not None:
                    target_values.append(value)
                strict = numeric(row, f"{canonical(target)}_AP50:95")
                if strict is not None:
                    ap5095_values.append(strict)
    return {
        "Method": LABELS[method],
        "Protocol A AP50": display(protocol_values.get("Protocol A")),
        "Protocol B AP50": display(protocol_values.get("Protocol B")),
        "Two-Protocol AP50 Mean": display(mean(protocol_values.values())),
        "Worst Target AP50": display(min(target_values) if target_values else None),
        "Two-Protocol AP50:95 Mean": display(mean(ap5095_values)),
        "Status": "complete" if protocol_values.get("Protocol A") is not None and protocol_values.get("Protocol B") is not None else "待填",
    }


def main() -> None:
    cfg, seeds, skip_training = parse_cfg("V4 Table 4: public DG and robustness baselines")
    extra = parse_extra_args()
    selected_integrated = [name.strip() for name in extra.methods.split(",") if name.strip()]
    unsupported = sorted(set(selected_integrated) - set(INTEGRATED_METHODS))
    if unsupported:
        raise ValueError(f"Integrated trainer does not support: {unsupported}. Put official results in each method's results.csv instead.")

    log_dir = RUNS_ROOT / LOG_NAME
    cfg = clone_cfg(cfg, output_root=str(log_dir))
    for protocol_name, source, targets in PROTOCOLS:
        table = f"{TABLE_NAME}/{protocol_name.lower().replace(' ', '_')}"
        run_grid(cfg, selected_integrated, source, ",".join(targets), table, seeds, skip_training, LOG_NAME)

    rows = collect_result_rows(str(log_dir), TABLE_NAME)
    rows.extend(read_external_results(EXTERNAL_METHODS))
    table_rows = [summarize_method(rows, method) for method in ALL_METHODS]
    out_dir = log_dir / TABLE_NAME
    write_csv(table_rows, out_dir / "table4_public_dg_baselines.csv")
    write_json(
        {
            "table": 4,
            "integrated_methods": selected_integrated,
            "external_methods": list(EXTERNAL_METHODS),
            "seeds": seeds,
            "skip_training": skip_training,
            "external_result_location": "code/other_method/<method>/results.csv",
        },
        out_dir / "experiment_manifest.json",
    )


if __name__ == "__main__":
    main()
