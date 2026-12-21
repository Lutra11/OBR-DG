from pathlib import Path
import sys
from typing import Dict, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from obr_dg.experiments._paper_common import (
    SUMMARY_METHODS,
    aggregate_by_method,
    collect_result_rows,
    method_label,
    metric_value,
    parse_cfg,
    rounded,
    target_avg,
    log_run_event,
    write_table_with_log,
)


TABLE_NAME = "table3_dual_protocol_summary"
PROTOCOL_A_TABLE = "table1_protocol_a_main"
PROTOCOL_B_TABLE = "table2_protocol_b_main"
LOG_NAME = "3_log"


def _metric(row: Dict[str, object], dataset: str) -> Optional[float]:
    return metric_value(row, dataset, "AP50")


def main() -> None:
    cfg, _, _ = parse_cfg("Table 3: dual-protocol target-domain AP50 summary")
    log_run_event(LOG_NAME, f"start dual protocol summary output_root={cfg.output_root}")
    protocol_a = aggregate_by_method(collect_result_rows(cfg.output_root, PROTOCOL_A_TABLE))
    protocol_b = aggregate_by_method(collect_result_rows(cfg.output_root, PROTOCOL_B_TABLE))
    log_run_event(LOG_NAME, f"loaded Protocol A methods={len(protocol_a)} Protocol B methods={len(protocol_b)}")

    rows = []
    for method in SUMMARY_METHODS:
        row_a = protocol_a.get(method, {"method": method})
        row_b = protocol_b.get(method, {"method": method})
        a_cvc = _metric(row_a, "cvc")
        a_flir = _metric(row_a, "flir")
        b_llvip = _metric(row_b, "llvip")
        b_cvc = _metric(row_b, "cvc")
        a_avg = target_avg(row_a, ["cvc", "flir"])
        b_avg = target_avg(row_b, ["llvip", "cvc"])
        available_avgs = [value for value in [a_avg, b_avg] if value is not None]
        available_targets = [value for value in [a_cvc, a_flir, b_llvip, b_cvc] if value is not None]
        rows.append(
            {
                "Method": method_label(method),
                "A: CVC AP50": rounded(a_cvc),
                "A: FLIR AP50": rounded(a_flir),
                "A Target Avg": rounded(a_avg),
                "B: LLVIP AP50": rounded(b_llvip),
                "B: CVC AP50": rounded(b_cvc),
                "B Target Avg": rounded(b_avg),
                "Two-protocol Avg": rounded(sum(available_avgs) / len(available_avgs) if available_avgs else None),
                "Two-protocol Worst": rounded(min(available_targets) if available_targets else None),
            }
        )

    out_dir = Path(cfg.output_root) / TABLE_NAME
    write_table_with_log(rows, out_dir / "manuscript_table3_dual_protocol_summary.csv", LOG_NAME)


if __name__ == "__main__":
    main()
