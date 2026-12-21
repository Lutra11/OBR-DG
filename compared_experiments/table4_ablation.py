import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1] / "OBR-DG_method"))

from obr_core import parse_args, run_methods


if __name__ == "__main__":
    cfg = parse_args()
    methods = ["source_only", "mcpda", "prediction_consistency", "object_relation", "obr_dg"]
    run_methods(cfg, methods, source="llvip", targets="cvc,flir", table="table4_ablation")
