import statistics
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from obr_dg.config.defaults import normalize_dataset_name
from obr_dg.experiments._paper_common import metric_value, target_avg, target_worst
from obr_dg.experiments._v4_common import RUNS_ROOT


FINAL_RUNS_ROOT = RUNS_ROOT / "final_design"
PROTOCOLS: Tuple[Tuple[str, str, Tuple[str, str]], ...] = (
    ("Protocol A", "llvip", ("cvc", "flir")),
    ("Protocol B", "flir", ("llvip", "cvc")),
)

DETECTOR_METHODS = ("c2former", "tfdet", "e2e_mfd", "m_specgene", "source_only", "obr_dg")
DG_METHODS = ("source_only", "augmix", "mixstyle", "swad", "oa_dg", "single_dgod", "divalign", "obr_dg")
INTEGRATED_DG_METHODS = ("source_only", "augmix", "mixstyle", "obr_dg")
EXTERNAL_DG_METHODS = ("swad", "oa_dg", "single_dgod", "divalign")
EXTERNAL_DETECTORS = ("c2former", "tfdet", "e2e_mfd", "m_specgene")

LABELS = {
    "c2former": "C2Former",
    "tfdet": "TFDet",
    "e2e_mfd": "E2E-MFD",
    "m_specgene": "M-SpecGene†",
    "source_only": "ICAFusion (Source Only)",
    "augmix": "AugMix",
    "mixstyle": "MixStyle",
    "swad": "SWAD",
    "oa_dg": "OA-DG",
    "single_dgod": "Single-DGOD",
    "divalign": "DivAlign",
    "mcpda": "MCPDA",
    "obr_dg": "ICAFusion + OBR-DG (Ours)",
}


def canonical(name: str) -> str:
    return normalize_dataset_name(name)


def protocol_slug(name: str) -> str:
    return name.lower().replace(" ", "_")


def numeric(value) -> Optional[float]:
    return float(value) if isinstance(value, (int, float)) else None


def mean(values: Iterable[Optional[float]]) -> Optional[float]:
    clean = [float(value) for value in values if value is not None]
    return statistics.fmean(clean) if clean else None


def std(values: Iterable[Optional[float]]) -> Optional[float]:
    clean = [float(value) for value in values if value is not None]
    if not clean:
        return None
    return statistics.pstdev(clean) if len(clean) > 1 else 0.0


def display(value: Optional[float], digits: int = 3):
    return round(float(value), digits) if value is not None else "待填"


def select(rows: Sequence[Dict[str, object]], method: str, source: str) -> List[Dict[str, object]]:
    source_name = canonical(source)
    return [row for row in rows if row.get("method") == method and canonical(str(row.get("source", ""))) == source_name]


def row_metric(row: Dict[str, object], source: str, dataset: str, metric: str) -> Optional[float]:
    dataset_name = canonical(dataset)
    key = f"source_{metric}" if dataset_name == canonical(source) else f"{dataset_name}_{metric}"
    return numeric(row.get(key))


def summarize_protocol_method(
    rows: Sequence[Dict[str, object]], method: str, source: str, targets: Sequence[str]
) -> Dict[str, object]:
    chosen = select(rows, method, source)
    completed = [
        row for row in chosen
        if all(row_metric(row, source, target, "AP50") is not None for target in targets)
        and (
            "same_split" not in row
            or str(row.get("same_split", "")).strip().lower() in {"yes", "true", "1", "是"}
        )
    ]
    detector_name = "ICAFusion"
    if method not in DG_METHODS and method not in {"source_only", "obr_dg"}:
        detector_name = str(next((row.get("detector") for row in completed if row.get("detector")), LABELS.get(method, method)))
    out: Dict[str, object] = {
        "Method": LABELS.get(method, method),
        "Base Detector": detector_name,
        "Target Data Used": "No",
        "Seeds": ",".join(str(seed) for seed in sorted({row.get("seed") for row in completed if isinstance(row.get("seed"), int)})),
        "Finished Runs": len(completed),
        "Status": "complete" if completed else "待填",
    }
    for dataset in (source, *targets):
        label = "FLIR" if canonical(dataset) == "FLIR-align-3class" else canonical(dataset)
        out[f"{label} AP50"] = display(mean(row_metric(row, source, dataset, "AP50") for row in chosen))
        out[f"{label} AP50:95"] = display(mean(row_metric(row, source, dataset, "AP50:95") for row in chosen))
    target_avgs = [target_avg(row, targets) for row in chosen]
    target_worsts = [target_worst(row, targets) for row in chosen]
    out["Target Avg"] = display(mean(target_avgs))
    out["Target Avg Std"] = display(std(target_avgs))
    out["Target Worst"] = display(mean(target_worsts))
    return out


def summarize_single_table(
    rows: Sequence[Dict[str, object]], methods: Sequence[str], source: str, targets: Sequence[str]
) -> List[Dict[str, object]]:
    return [summarize_protocol_method(rows, method, source, targets) for method in methods]


def result_root(table_number: int, name: str) -> Path:
    path = FINAL_RUNS_ROOT / f"table_{table_number:02d}_{name}"
    path.mkdir(parents=True, exist_ok=True)
    return path


def ablation_summary(
    rows: Sequence[Dict[str, object]], method: str, source: str = "llvip", targets: Sequence[str] = ("cvc", "flir")
) -> Dict[str, object]:
    chosen = select(rows, method, source)
    out: Dict[str, object] = {
        "Method": LABELS.get(method, method),
        "Source AP50": display(mean(metric_value(row, source, "AP50") for row in chosen)),
        "Target Avg": display(mean(target_avg(row, targets) for row in chosen)),
        "Target Avg Std": display(std(target_avg(row, targets) for row in chosen)),
        "Target Worst": display(mean(target_worst(row, targets) for row in chosen)),
        "Finished Runs": len(chosen),
    }
    for target in targets:
        label = "FLIR" if canonical(target) == "FLIR-align-3class" else canonical(target)
        out[f"{label} AP50"] = display(mean(metric_value(row, target, "AP50") for row in chosen))
        out[f"{label} AP50:95"] = display(mean(metric_value(row, target, "AP50:95") for row in chosen))
    return out
