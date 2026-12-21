from pathlib import Path
import sys
from typing import Dict, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from obr_dg.experiments._v4_common import PROTOCOLS, RUNS_ROOT, canonical, display, mean, numeric, read_external_results, write_csv, write_json


LOG_NAME = "19_log"
TABLE_NAME = "rgbt_external_comparison"
METHODS = ("baanet", "c2former", "daff", "tfdet", "mmpedet", "e2e_mfd", "m_specgene")
LABELS = {
    "baanet": "BAANet",
    "c2former": "C2Former",
    "daff": "DaFF",
    "tfdet": "TFDet",
    "mmpedet": "MMPeDet",
    "e2e_mfd": "E2E-MFD",
    "m_specgene": "M-SpecGene",
}


def summarize(rows: Sequence[Dict[str, object]], method: str) -> Dict[str, object]:
    per_protocol = {}
    all_targets = []
    matched_split = True
    for protocol, source, targets in PROTOCOLS:
        selected = [row for row in rows if row.get("method") == method and canonical(str(row.get("source", ""))) == canonical(source)]
        per_protocol[protocol] = mean(numeric(row, "Target Avg") for row in selected)
        matched_split = matched_split and all(str(row.get("same_split", "")).lower() in {"yes", "true", "1", "是"} for row in selected)
        for row in selected:
            all_targets.extend(numeric(row, f"{canonical(target)}_AP50") for target in targets)
    all_targets = [value for value in all_targets if value is not None]
    complete = all(per_protocol.get(protocol) is not None for protocol, _, _ in PROTOCOLS)
    return {
        "Method": LABELS[method],
        "Same Split Reproduction": "Yes" if complete and matched_split else "待填",
        "Target Data Used in Training": "No",
        "Protocol A AP50": display(per_protocol.get("Protocol A")),
        "Protocol B AP50": display(per_protocol.get("Protocol B")),
        "Two-Protocol Mean": display(mean(per_protocol.values())),
        "Worst Target": display(min(all_targets) if all_targets else None),
        "Status": "complete" if complete and matched_split else "待填",
    }


def main() -> None:
    rows = read_external_results(METHODS)
    table_rows = [summarize(rows, method) for method in METHODS]
    out_dir = RUNS_ROOT / LOG_NAME / TABLE_NAME
    write_csv(table_rows, out_dir / "table5_rgbt_external_comparison.csv")
    write_json(
        {
            "table": 5,
            "methods": list(METHODS),
            "input": "code/other_method/<method>/results.csv",
            "rule": "Only same-split reproductions can be marked complete.",
        },
        out_dir / "experiment_manifest.json",
    )


if __name__ == "__main__":
    main()
