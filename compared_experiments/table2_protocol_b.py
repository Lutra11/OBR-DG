import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1] / "OBR-DG_method"))

from obr_core import parse_args, run_methods


if __name__ == "__main__":
    cfg = parse_args()
    methods = ["rgb_only", "thermal_only", "source_only", "mixstyle", "modality_dropout", "mcpda", "obr_dg"]
    run_methods(cfg, methods, source="flir", targets="llvip,cvc", table="table2_protocol_b")
