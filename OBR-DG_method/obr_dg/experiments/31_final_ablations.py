import argparse
from dataclasses import asdict
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from obr_dg.experiments._paper_common import clone_cfg, collect_result_rows, parse_cfg, run_grid
from obr_dg.experiments._v4_common import write_csv, write_json
from obr_dg.experiments.final_design import FINAL_RUNS_ROOT, ablation_summary, result_root


SOURCE = "llvip"
TARGETS = "cvc,flir"
TARGET_LIST = ("cvc", "flir")


def selected_tables() -> set[int]:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--tables", default="7,8,9,10")
    args, _ = parser.parse_known_args()
    return {int(item.strip()) for item in args.tables.split(",") if item.strip()}


def run_table7(cfg, seeds, skip_training: bool) -> None:
    specs = (
        ("source_only", "Source Only", "", "", "None"),
        ("mcpda_rgb_only", "RGB-only Shift", "Yes", "", "RGB only"),
        ("mcpda_thermal_only", "Thermal-only Shift", "", "Yes", "Thermal only"),
        ("mcpda_shared", "Joint Shared Shift", "Yes", "Yes", "Shared / correlated"),
        ("augmix", "AugMix", "Yes", "Yes", "Generic augmentation"),
        ("mcpda", "MCPDA", "Yes", "Yes", "Modality-specific independent"),
    )
    table = "table_07_mcpda_ablation"
    methods = tuple(item[0] for item in specs)
    rows = run_grid(cfg, methods, SOURCE, TARGETS, table, seeds, skip_training, "31_log")
    output = []
    for method, label, rgb_shift, thermal_shift, sampling in specs:
        row = ablation_summary(rows, method)
        row.update({"Setting": label, "RGB Shift": rgb_shift, "Thermal Shift": thermal_shift, "RGB/T Appearance Sampling": sampling})
        output.append(row)
    out = result_root(7, "mcpda_ablation")
    write_csv(output, out / "table07_mcpda_ablation.csv")
    write_json({"source": SOURCE, "targets": TARGETS, "methods": list(methods), "seeds": seeds}, out / "experiment_manifest.json")


def run_table8(cfg, seeds, skip_training: bool) -> None:
    specs = (
        ("source_only", "A0", "", "", "", "", ""),
        ("mcpda", "A1", "Yes", "", "", "", ""),
        ("prediction_consistency", "A2", "Yes", "Yes", "Yes", "", ""),
        ("object_relation", "A3", "Yes", "Yes", "", "Yes", ""),
        ("obr_dg", "A4", "Yes", "Yes", "", "Yes", "Yes"),
    )
    table = "table_08_component_ablation"
    methods = tuple(item[0] for item in specs)
    rows = run_grid(cfg, methods, SOURCE, TARGETS, table, seeds, skip_training, "31_log")
    output = []
    for method, identifier, mcpda, ema, pred, obj, bg in specs:
        row = ablation_summary(rows, method)
        row.update({"ID": identifier, "MCPDA": mcpda, "EMA Teacher": ema, "Prediction Consistency": pred, "Object Relation": obj, "Object-Background Relation": bg})
        output.append(row)
    out = result_root(8, "component_ablation")
    write_csv(output, out / "table08_component_ablation.csv")
    write_json({"source": SOURCE, "targets": TARGETS, "methods": list(methods), "seeds": seeds}, out / "experiment_manifest.json")


def run_table9(cfg, seeds, skip_training: bool) -> None:
    specs = (
        ("mcpda", "MCPDA only", "None"),
        ("prediction_consistency", "Prediction Consistency", "Detector predictions"),
        ("feature_l1", "Feature L1", "Absolute local features"),
        ("direct_rgbt", "RGB-T Direct Alignment", "RGB/T absolute features"),
        ("full_gram", "Global Gram", "Global relational statistics"),
        ("object_relation", "Object Relation", "Object-level RGB/T/F relation"),
        ("obr_dg", "OBRC", "Object + local-background relation"),
    )
    table = "table_09_consistency"
    methods = tuple(item[0] for item in specs)
    rows = run_grid(cfg, methods, SOURCE, TARGETS, table, seeds, skip_training, "31_log")
    output = []
    for method, strategy, target in specs:
        row = ablation_summary(rows, method)
        row.update({"Consistency Strategy": strategy, "Constraint Target": target})
        output.append(row)
    out = result_root(9, "consistency")
    write_csv(output, out / "table09_consistency_strategies.csv")
    write_json({"source": SOURCE, "targets": TARGETS, "methods": list(methods), "seeds": seeds}, out / "experiment_manifest.json")


def run_table10(cfg, seeds, skip_training: bool) -> None:
    specs = (
        ("relation_rgb_t_object", "RGB-T Object", "", "", "", 0.0, "rgb_t_object"),
        ("relation_rgb_t_f_object", "RGB-T-F Object", "Yes", "", "", 0.0, "rgb_t_f_object"),
        ("relation_object_background", "+ Object-Background", "Yes", "Yes", "", 0.0, "object_background"),
        ("obr_dg", "Full OBRC", "Yes", "Yes", "Yes", 0.25, "full"),
        ("obr_dg", "Full OBRC", "Yes", "Yes", "Yes", 0.50, "full"),
        ("obr_dg", "Full OBRC", "Yes", "Yes", "Yes", 1.00, "full"),
    )
    output = []
    for index, (method, setting, fusion, background, bg_cross, eta, graph) in enumerate(specs, start=1):
        table = f"table_10_relation_graph/setting_{index:02d}"
        local_cfg = clone_cfg(cfg, bg_eta=eta, relation_graph=graph)
        run_grid(local_cfg, (method,), SOURCE, TARGETS, table, seeds, skip_training, "31_log")
        rows = collect_result_rows(str(FINAL_RUNS_ROOT), table)
        row = ablation_summary(rows, method)
        row.update({"Setting": setting, "Fusion Object": fusion, "Local Background": background, "Background Cross-Modal Edge": bg_cross, "eta": eta})
        output.append(row)
    out = result_root(10, "relation_graph")
    write_csv(output, out / "table10_relation_graph_design.csv")
    write_json({"source": SOURCE, "targets": TARGETS, "settings": [item[1] for item in specs], "seeds": seeds}, out / "experiment_manifest.json")


def main() -> None:
    cfg, seeds, skip_training = parse_cfg("Final Tables 7-10: internal OBR-DG ablations")
    tables = selected_tables()
    cfg = clone_cfg(cfg, detector="icafusion", output_root=str(FINAL_RUNS_ROOT), bg_eta=0.25, relation_graph="full")
    if 7 in tables:
        run_table7(cfg, seeds, skip_training)
    if 8 in tables:
        run_table8(cfg, seeds, skip_training)
    if 9 in tables:
        run_table9(cfg, seeds, skip_training)
    if 10 in tables:
        run_table10(cfg, seeds, skip_training)
    write_json({"cfg": asdict(cfg), "tables": sorted(tables), "seeds": seeds, "skip_training": skip_training}, FINAL_RUNS_ROOT / "tables_07_10_manifest.json")


if __name__ == "__main__":
    main()
