import argparse
import csv
from pathlib import Path
import sys
from typing import Dict, List

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from obr_dg.experiments._v4_common import OTHER_METHOD_DIR


DEFAULT_METHODS = (
    "swad",
    "single_dgod",
    "divalign",
    "c2former",
    "tfdet",
    "e2e_mfd",
    "m_specgene",
)
SOURCES = ("LLVIP", "FLIR-align-3class")
FIELDS = (
    "method",
    "detector",
    "source",
    "seed",
    "same_split",
    "source_AP50",
    "source_AP50:95",
    "LLVIP_AP50",
    "LLVIP_AP50:95",
    "CVC-14_AP50",
    "CVC-14_AP50:95",
    "FLIR-align-3class_AP50",
    "FLIR-align-3class_AP50:95",
    "Target Avg",
    "Target Worst",
    "params_m",
    "gflops",
    "train_seconds",
)


def parse_args():
    parser = argparse.ArgumentParser(description="Expand external-method result templates to all protocol/seed runs")
    parser.add_argument("--methods", default=",".join(DEFAULT_METHODS))
    parser.add_argument("--seeds", default="42,43,44")
    return parser.parse_args()


def read_rows(path: Path) -> List[Dict[str, str]]:
    if not path.exists() or path.stat().st_size == 0:
        return []
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def main() -> None:
    args = parse_args()
    methods = [item.strip() for item in args.methods.split(",") if item.strip()]
    seeds = [int(item.strip()) for item in args.seeds.split(",") if item.strip()]
    for method in methods:
        path = OTHER_METHOD_DIR / method / "results.csv"
        existing = {(row.get("source"), str(row.get("seed"))): row for row in read_rows(path)}
        rows = []
        for source in SOURCES:
            for seed in seeds:
                row = {field: "待填" for field in FIELDS}
                row.update(existing.get((source, str(seed)), {}))
                row.update({"method": method, "source": source, "seed": seed})
                rows.append(row)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="", encoding="utf-8-sig") as handle:
            writer = csv.DictWriter(handle, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        print(f"{method}: wrote {len(rows)} rows to {path}")


if __name__ == "__main__":
    main()
