import argparse
import csv
from pathlib import Path
import statistics
import sys
from typing import Dict, List, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
from torch.utils.data import DataLoader, Dataset

from obr_dg.data import RGBTDetectionDataset, collate_fn
from obr_dg.engine.evaluator import decode_predictions, evaluate_ap
from obr_dg.experiments._paper_common import parse_cfg
from obr_dg.experiments._v4_common import PROTOCOLS, RUNS_ROOT, display, find_checkpoint, load_checkpoint_model, write_csv, write_json
from obr_dg.utils.boxes import box_iou, yolo_to_xyxy


LOG_NAME = "24_log"
TABLE_NAME = "subgroup_error_analysis"
METHODS = ("source_only", "obr_dg")


class IndexSubset(Dataset):
    def __init__(self, base: Dataset, indices: Sequence[int]) -> None:
        self.base = base
        self.indices = list(indices)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index: int):
        return self.base[self.indices[index]]


def parse_extra_args():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--checkpoint-roots", default=f"{RUNS_ROOT / '11_log'},{RUNS_ROOT / '18_log'}")
    parser.add_argument("--metadata-csv", default="")
    parser.add_argument("--methods", default=",".join(METHODS))
    parser.add_argument("--conf-thres", type=float, default=0.01)
    return parser.parse_known_args()[0]


def read_metadata(path: str) -> Dict[str, Dict[str, str]]:
    if not path or not Path(path).exists():
        return {}
    with Path(path).open("r", newline="", encoding="utf-8-sig") as handle:
        return {row["stem"]: row for row in csv.DictReader(handle) if row.get("stem")}


def build_groups(dataset: RGBTDetectionDataset, image_size: int, metadata: Dict[str, Dict[str, str]]) -> Dict[str, List[int]]:
    groups: Dict[str, List[int]] = {"scale_small": [], "scale_medium": [], "scale_large": []}
    small_threshold = (32 / image_size) ** 2
    medium_threshold = (96 / image_size) ** 2
    for index in range(len(dataset)):
        item = dataset[index]
        labels = item["labels"]
        areas = (labels[:, 3] * labels[:, 4]).tolist() if labels.numel() else []
        area = statistics.median(areas) if areas else 0.0
        group = "scale_small" if area < small_threshold else "scale_medium" if area < medium_threshold else "scale_large"
        groups[group].append(index)
        row = metadata.get(str(item["stem"]), {})
        for field in ("light", "occlusion", "crowding", "alignment_quality"):
            value = str(row.get(field, "")).strip().lower()
            if value:
                groups.setdefault(f"{field}_{value}", []).append(index)
    return {name: indices for name, indices in groups.items() if indices}


def error_counts(model, loader: DataLoader, device: torch.device, conf_thres: float) -> Dict[str, int]:
    tp = fp = fn = 0
    model.eval()
    with torch.no_grad():
        for batch in loader:
            pred, _ = model(batch["rgb"].to(device), batch["tir"].to(device))
            detections = decode_predictions(pred, conf_thres=conf_thres)
            for det, labels in zip(detections, batch["labels"]):
                gt = yolo_to_xyxy(labels.to(device))
                matched = torch.zeros(gt.shape[0], dtype=torch.bool, device=device)
                if det.numel() and gt.numel():
                    ious = box_iou(det[:, :4], gt)
                    for index in range(det.shape[0]):
                        best_iou, best_gt = ious[index].max(0)
                        if best_iou >= 0.5 and not matched[best_gt]:
                            matched[best_gt] = True
                            tp += 1
                        else:
                            fp += 1
                else:
                    fp += int(det.shape[0])
                fn += int((~matched).sum())
    return {"TP": tp, "FP": fp, "FN": fn}


def main() -> None:
    cfg, seeds, _ = parse_cfg("V4 Table 15: scale, scene, and error subgroup analysis")
    extra = parse_extra_args()
    methods = [item.strip() for item in extra.methods.split(",") if item.strip()]
    roots = [Path(item.strip()) for item in extra.checkpoint_roots.split(",") if item.strip()]
    metadata = read_metadata(extra.metadata_csv)
    device = torch.device(cfg.device if cfg.device == "cpu" or torch.cuda.is_available() else "cpu")
    raw_rows = []

    for protocol, source, targets in PROTOCOLS:
        for target in targets:
            dataset = RGBTDetectionDataset(cfg.dataset_root, target, "test", cfg.image_size, cfg.max_eval_samples, "rgbt", False)
            groups = build_groups(dataset, cfg.image_size, metadata)
            for seed in seeds:
                for method in methods:
                    checkpoint = next((path for root in roots if (path := find_checkpoint(root, method, source, seed))), None)
                    if checkpoint is None:
                        raw_rows.append({"Protocol": protocol, "Target": target, "Method": method, "Seed": seed, "Status": "checkpoint missing"})
                        continue
                    model, _ = load_checkpoint_model(checkpoint, method, device)
                    for group, indices in groups.items():
                        subset = IndexSubset(dataset, indices)
                        loader = DataLoader(subset, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.workers, collate_fn=collate_fn)
                        metrics = evaluate_ap(model, loader, device, [0.5])
                        counts = error_counts(model, loader, device, extra.conf_thres)
                        raw_rows.append(
                            {
                                "Protocol": protocol,
                                "Target": target,
                                "Group": group,
                                "Samples": len(indices),
                                "Method": method,
                                "Seed": seed,
                                "AP50": metrics["AP50"],
                                **counts,
                                "Status": "complete",
                            }
                        )

    table_rows = []
    groups = sorted({str(row.get("Group")) for row in raw_rows if row.get("Group")})
    for group in groups:
        row: Dict[str, object] = {"Group": group}
        sample_counts = [int(item["Samples"]) for item in raw_rows if item.get("Group") == group and isinstance(item.get("Samples"), int)]
        row["Mean Samples per Target"] = round(statistics.fmean(sample_counts), 1) if sample_counts else "待填"
        for method in methods:
            selected = [item for item in raw_rows if item.get("Group") == group and item.get("Method") == method and isinstance(item.get("AP50"), (int, float))]
            row[f"{method} AP50"] = display(statistics.fmean(float(item["AP50"]) for item in selected) if selected else None)
            row[f"{method} FP"] = round(statistics.fmean(int(item["FP"]) for item in selected), 1) if selected else "待填"
            row[f"{method} FN"] = round(statistics.fmean(int(item["FN"]) for item in selected), 1) if selected else "待填"
        if all(isinstance(row.get(f"{method} AP50"), (int, float)) for method in ("source_only", "obr_dg")):
            row["OBR-DG Absolute Gain"] = round(float(row["obr_dg AP50"]) - float(row["source_only AP50"]), 3)
        else:
            row["OBR-DG Absolute Gain"] = "待填"
        table_rows.append(row)

    out_dir = RUNS_ROOT / LOG_NAME / TABLE_NAME
    write_csv(raw_rows, out_dir / "raw_subgroups.csv")
    write_csv(table_rows, out_dir / "table15_subgroup_error_analysis.csv")
    write_json(
        {
            "table": 15,
            "methods": methods,
            "seeds": seeds,
            "metadata_csv": extra.metadata_csv,
            "automatic_groups": ["scale_small", "scale_medium", "scale_large"],
            "optional_metadata_columns": ["stem", "light", "occlusion", "crowding", "alignment_quality"],
        },
        out_dir / "experiment_manifest.json",
    )


if __name__ == "__main__":
    main()
