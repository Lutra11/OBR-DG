import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1] / "OBR-DG_method"))

from obr_core import collect_result_rows, parse_args, write_csv


if __name__ == "__main__":
    cfg = parse_args()
    rows = []
    for table in ["table1_protocol_a", "table2_protocol_b"]:
        rows.extend(collect_result_rows(cfg.output_root, table))
    write_csv(rows, Path(cfg.output_root) / "table3_summary" / "table_results.csv")
    print(f"summary rows: {len(rows)}")
