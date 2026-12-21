import argparse
import csv
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from obr_dg.experiments._paper_common import experiment_log_dir, log_run_event, rounded, write_json, write_table_with_log


TABLE_NAME = "final_protocol_ab_summary"
LOG_NAME = "12_log"


def parse_extra_args():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument(
        "--final-main-csv",
        default=str(Path(__file__).resolve().parents[1] / "runs" / "11_log" / "final_main_table" / "final_main_table.csv"),
    )
    return parser.parse_known_args()[0]


def read_rows(path: Path):
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def to_float(value):
    try:
        return float(value)
    except Exception:
        return None


def row_for(rows, protocol, method):
    for row in rows:
        if row.get("Protocol") == protocol and row.get("Method") == method:
            return row
    return {}


def main() -> None:
    extra = parse_extra_args()
    source_csv = Path(extra.final_main_csv)
    rows = read_rows(source_csv)
    log_run_event(LOG_NAME, f"load final main table path={source_csv} rows={len(rows)}")

    methods = ["Source Only", "MCPDA", "Object Relation", "Final Method"]
    table_rows = []
    for method in methods:
        a = row_for(rows, "Protocol A", method)
        b = row_for(rows, "Protocol B", method)
        a_avg = to_float(a.get("Target Avg Mean"))
        b_avg = to_float(b.get("Target Avg Mean"))
        a_worst = to_float(a.get("Target Worst Mean"))
        b_worst = to_float(b.get("Target Worst Mean"))
        avg_values = [v for v in [a_avg, b_avg] if v is not None]
        worst_values = [v for v in [a_worst, b_worst] if v is not None]
        table_rows.append(
            {
                "Method": method,
                "A Target Avg Mean": rounded(a_avg),
                "A Target Avg Std": a.get("Target Avg Std", "--"),
                "B Target Avg Mean": rounded(b_avg),
                "B Target Avg Std": b.get("Target Avg Std", "--"),
                "Two-protocol Avg": rounded(sum(avg_values) / len(avg_values) if avg_values else None),
                "Two-protocol Worst": rounded(min(worst_values) if worst_values else None),
                "A Finished Runs": a.get("Finished Runs", "--"),
                "B Finished Runs": b.get("Finished Runs", "--"),
            }
        )

    valid = [row for row in table_rows if isinstance(row.get("Two-protocol Avg"), (int, float))]
    best = max(valid, key=lambda row: row["Two-protocol Avg"], default=None)
    if best:
        best["Best Two-protocol Avg"] = "Yes"
    for row in table_rows:
        row.setdefault("Best Two-protocol Avg", "")

    out_dir = experiment_log_dir(LOG_NAME) / TABLE_NAME
    write_table_with_log(table_rows, out_dir / "final_protocol_ab_summary.csv", LOG_NAME)
    write_json({"table": TABLE_NAME, "source_csv": str(source_csv), "rows": len(rows)}, out_dir / "experiment_manifest.json")


if __name__ == "__main__":
    main()
