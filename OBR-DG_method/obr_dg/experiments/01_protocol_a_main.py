from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from obr_dg.experiments._paper_common import (
    MAIN_METHODS,
    main_protocol_table,
    parse_cfg,
    run_grid,
    write_manifest,
    write_table_with_log,
)


TABLE_NAME = "table1_protocol_a_main"
SOURCE = "llvip"
TARGETS = "cvc,flir"
LOG_NAME = "1_log"


def main() -> None:
    cfg, seeds, skip_training = parse_cfg("Table 1: Protocol A main results, LLVIP -> CVC-14 and Aligned-FLIR")
    rows = run_grid(cfg, MAIN_METHODS, SOURCE, TARGETS, TABLE_NAME, seeds, skip_training, LOG_NAME)
    table_rows = main_protocol_table(rows, MAIN_METHODS, SOURCE, ["cvc", "flir"])
    out_dir = Path(cfg.output_root) / TABLE_NAME
    write_table_with_log(table_rows, out_dir / "manuscript_table1_protocol_a.csv", LOG_NAME)
    write_manifest(out_dir / "experiment_manifest.json", cfg, seeds, MAIN_METHODS, SOURCE, TARGETS)


if __name__ == "__main__":
    main()
