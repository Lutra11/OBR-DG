import argparse
from pathlib import Path
import sys
from typing import Dict, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from obr_dg.experiments._paper_common import clone_cfg, collect_result_rows, parse_cfg, run_grid
from obr_dg.experiments._v4_common import PROTOCOLS, RUNS_ROOT, canonical, display, mean, numeric, read_external_results, write_csv, write_json


LOG_NAME = "20_log"
TABLE_NAME = "detector_transfer"
EXTERNAL_METHODS = ("baanet", "c2former", "tfdet", "mmpedet", "e2e_mfd", "m_specgene")


def parse_extra_args():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--run-current-detector", action="store_true")
    return parser.parse_known_args()[0]


def summarize(rows: Sequence[Dict[str, object]], detector: str, method: str) -> Dict[str, object]:
    protocol_values = {}
    target_values = []
    params = gflops = None
    for protocol, source, targets in PROTOCOLS:
        selected = [
            row for row in rows
            if row.get("method") == method
            and canonical(str(row.get("source", ""))) == canonical(source)
            and str(row.get("detector", detector)) == detector
        ]
        protocol_values[protocol] = mean(numeric(row, "Target Avg") for row in selected)
        for row in selected:
            params = numeric(row, "params_m") or params
            gflops = numeric(row, "gflops") or gflops
            target_values.extend(numeric(row, f"{canonical(target)}_AP50") for target in targets)
    target_values = [value for value in target_values if value is not None]
    return {
        "Detector": detector,
        "Method": "OBR-DG" if method == "obr_dg" else "Source Only" if method == "source_only" else method,
        "Params (M)": display(params),
        "GFLOPs": display(gflops),
        "Protocol A": display(protocol_values.get("Protocol A")),
        "Protocol B": display(protocol_values.get("Protocol B")),
        "Two-Protocol Mean": display(mean(protocol_values.values())),
        "Worst Target": display(min(target_values) if target_values else None),
    }


def main() -> None:
    cfg, seeds, skip_training = parse_cfg("V4 Table 9: transfer across detector families")
    extra = parse_extra_args()
    log_dir = RUNS_ROOT / LOG_NAME
    if extra.run_current_detector:
        cfg = clone_cfg(cfg, output_root=str(log_dir))
        for protocol, source, targets in PROTOCOLS:
            run_grid(
                cfg,
                ("source_only", "obr_dg"),
                source,
                ",".join(targets),
                f"{TABLE_NAME}/{protocol.lower().replace(' ', '_')}",
                seeds,
                skip_training,
                LOG_NAME,
            )

    rows = collect_result_rows(str(log_dir), TABLE_NAME)
    for row in rows:
        row["detector"] = "Current Tiny RGBT"
    external = read_external_results(EXTERNAL_METHODS)
    rows.extend(external)
    detector_methods = sorted({(str(row.get("detector", row.get("method", "待填"))), str(row.get("method", ""))) for row in rows if row.get("method")})
    table_rows = [summarize(rows, detector, method) for detector, method in detector_methods]
    if not table_rows:
        table_rows = [summarize([], "Current Tiny RGBT", method) for method in ("source_only", "obr_dg")]
    out_dir = log_dir / TABLE_NAME
    write_csv(table_rows, out_dir / "table9_detector_transfer.csv")
    write_json(
        {
            "table": 9,
            "run_current_detector": extra.run_current_detector,
            "external_methods": list(EXTERNAL_METHODS),
            "seeds": seeds,
        },
        out_dir / "experiment_manifest.json",
    )


if __name__ == "__main__":
    main()
