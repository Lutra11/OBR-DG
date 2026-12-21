import argparse
from dataclasses import asdict
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from obr_dg.experiments._paper_common import clone_cfg, collect_result_rows, parse_cfg, run_grid
from obr_dg.experiments._v4_common import read_external_results, write_csv, write_json
from obr_dg.experiments.final_design import (
    DETECTOR_METHODS,
    DG_METHODS,
    EXTERNAL_DETECTORS,
    EXTERNAL_DG_METHODS,
    FINAL_RUNS_ROOT,
    INTEGRATED_DG_METHODS,
    PROTOCOLS,
    result_root,
    summarize_single_table,
)


def parse_sections() -> set[str]:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--sections", default="protocols,detectors,dg,fairness")
    args, _ = parser.parse_known_args()
    return {item.strip().lower() for item in args.sections.split(",") if item.strip()}


def write_protocol_table(cfg) -> None:
    rows = [
        {
            "Protocol": "A",
            "Training Source": "LLVIP-Train",
            "Source Validation": "LLVIP-Val",
            "Unseen Target 1": "CVC-14-Test",
            "Unseen Target 2": "Aligned-FLIR-Test",
            "Target Used During Training": "No",
        },
        {
            "Protocol": "B",
            "Training Source": "Aligned-FLIR-Train",
            "Source Validation": "Aligned-FLIR-Val",
            "Unseen Target 1": "LLVIP-Test",
            "Unseen Target 2": "CVC-14-Test",
            "Target Used During Training": "No",
        },
    ]
    out = result_root(1, "protocols")
    write_csv(rows, out / "table01_protocols.csv")
    write_json(
        {
            "detector": cfg.detector,
            "rule": "No labeled or unlabeled target samples may be used for training, tuning, model selection, or statistics.",
        },
        out / "experiment_manifest.json",
    )


def run_core_comparisons(cfg, seeds, skip_training: bool, methods) -> None:
    for protocol, source, targets in PROTOCOLS:
        table_name = f"core_comparisons/{protocol.lower().replace(' ', '_')}"
        run_grid(cfg, methods, source, ",".join(targets), table_name, seeds, skip_training, "30_log")


def run_detector_tables(cfg) -> None:
    external = read_external_results(EXTERNAL_DETECTORS)
    for table_no, (protocol, source, targets) in zip((2, 3), PROTOCOLS):
        table_name = f"core_comparisons/{protocol.lower().replace(' ', '_')}"
        rows = collect_result_rows(str(FINAL_RUNS_ROOT), table_name) + external
        out = result_root(table_no, f"detectors_{protocol[-1].lower()}")
        write_csv(summarize_single_table(rows, DETECTOR_METHODS, source, targets), out / f"table{table_no:02d}_detector_comparison.csv")
        write_json(
            {
                "protocol": protocol,
                "source": source,
                "targets": list(targets),
                "methods": list(DETECTOR_METHODS),
                "same_evaluator_required": True,
                "external_results": "code/other_method/<method>/results.csv",
            },
            out / "experiment_manifest.json",
        )


def run_dg_tables(cfg) -> None:
    external = read_external_results(EXTERNAL_DG_METHODS)
    for table_no, (protocol, source, targets) in zip((4, 5), PROTOCOLS):
        table_name = f"core_comparisons/{protocol.lower().replace(' ', '_')}"
        rows = collect_result_rows(str(FINAL_RUNS_ROOT), table_name) + external
        out = result_root(table_no, f"dg_{protocol[-1].lower()}")
        write_csv(summarize_single_table(rows, DG_METHODS, source, targets), out / f"table{table_no:02d}_dg_comparison.csv")
        write_json(
            {
                "protocol": protocol,
                "base_detector": "ICAFusion",
                "source": source,
                "targets": list(targets),
                "integrated_methods": list(INTEGRATED_DG_METHODS),
                "external_methods": list(EXTERNAL_DG_METHODS),
                "target_data_used": False,
            },
            out / "experiment_manifest.json",
        )


def write_fairness_table() -> None:
    rows = [
        {"Method": "AugMix", "Main Principle": "Input augmentation", "RGB-T Adaptation": "Shared geometry; method-specific appearance augmentation", "Base Detector": "ICAFusion", "Target Data": "No"},
        {"Method": "MixStyle", "Main Principle": "Feature-statistics perturbation", "RGB-T Adaptation": "Fixed feature insertion point", "Base Detector": "ICAFusion", "Target Data": "No"},
        {"Method": "SWAD", "Main Principle": "Optimization / weight averaging", "RGB-T Adaptation": "Detector unchanged", "Base Detector": "ICAFusion", "Target Data": "No"},
        {"Method": "OA-DG", "Main Principle": "Object-aware DGOD", "RGB-T Adaptation": "Object-aware core adapted to paired RGB-T", "Base Detector": "ICAFusion", "Target Data": "No"},
        {"Method": "Single-DGOD", "Main Principle": "Detection-specific single-source DG", "RGB-T Adaptation": "Original DG core adapted to paired RGB-T", "Base Detector": "ICAFusion", "Target Data": "No"},
        {"Method": "DivAlign", "Main Principle": "Diversification + alignment", "RGB-T Adaptation": "Diversification/alignment adapted to RGB-T", "Base Detector": "ICAFusion", "Target Data": "No"},
        {"Method": "OBR-DG", "Main Principle": "MCPDA + OBRC", "RGB-T Adaptation": "Native method", "Base Detector": "ICAFusion", "Target Data": "No"},
    ]
    out = result_root(6, "fairness")
    write_csv(rows, out / "table06_fair_comparison_settings.csv")


def main() -> None:
    cfg, seeds, skip_training = parse_cfg("Final Tables 1-6: protocols and external comparisons")
    sections = parse_sections()
    cfg = clone_cfg(cfg, detector="icafusion", output_root=str(FINAL_RUNS_ROOT))
    if "protocols" in sections:
        write_protocol_table(cfg)
    if {"detectors", "dg"} & sections:
        methods = INTEGRATED_DG_METHODS if "dg" in sections else ("source_only", "obr_dg")
        run_core_comparisons(cfg, seeds, skip_training, methods)
    if "detectors" in sections:
        run_detector_tables(cfg)
    if "dg" in sections:
        run_dg_tables(cfg)
    if "fairness" in sections:
        write_fairness_table()
    write_json({"cfg": asdict(cfg), "seeds": seeds, "sections": sorted(sections), "skip_training": skip_training}, FINAL_RUNS_ROOT / "tables_01_06_manifest.json")


if __name__ == "__main__":
    main()
