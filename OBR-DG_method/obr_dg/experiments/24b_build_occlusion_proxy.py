import argparse
import csv
from pathlib import Path
import shutil
import sys
from typing import Dict, Iterable, List, Tuple


PROJECT_ROOT = Path(__file__).resolve().parents[0]
PACKAGE_ROOT = Path(r"E:\OBR-DG\code\OBR-DG_method")
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

from obr_dg.data.rgbt_dataset import RGBTDetectionDataset, read_yolo_labels


DATASETS = ("LLVIP", "CVC-14", "FLIR-align-3class")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Add reproducible bbox-overlap/border occlusion proxy labels to subgroup metadata"
    )
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--metadata-csv", required=True)
    parser.add_argument("--output", default="", help="Default: overwrite metadata after creating a .pre_occlusion backup")
    parser.add_argument("--partial-overlap", type=float, default=0.12)
    parser.add_argument("--heavy-overlap", type=float, default=0.50)
    parser.add_argument("--border-epsilon", type=float, default=0.01)
    return parser.parse_args()


def box_statistics(labels, border_epsilon: float) -> Tuple[float, float, int]:
    if labels.numel() == 0:
        return 0.0, 0.0, 0

    boxes = []
    border_count = 0
    for row in labels:
        cx, cy, width, height = (float(value) for value in row[1:5])
        x1, y1 = cx - width / 2.0, cy - height / 2.0
        x2, y2 = cx + width / 2.0, cy + height / 2.0
        boxes.append((x1, y1, x2, y2))
        if x1 <= border_epsilon or y1 <= border_epsilon or x2 >= 1.0 - border_epsilon or y2 >= 1.0 - border_epsilon:
            border_count += 1

    max_overlap = 0.0
    overlap_events = 0
    for index, first in enumerate(boxes):
        first_area = max(0.0, first[2] - first[0]) * max(0.0, first[3] - first[1])
        for second in boxes[index + 1 :]:
            second_area = max(0.0, second[2] - second[0]) * max(0.0, second[3] - second[1])
            intersection = max(0.0, min(first[2], second[2]) - max(first[0], second[0])) * max(
                0.0, min(first[3], second[3]) - max(first[1], second[1])
            )
            denominator = min(first_area, second_area)
            overlap = intersection / denominator if denominator > 0 else 0.0
            max_overlap = max(max_overlap, overlap)
            if overlap >= 0.25:
                overlap_events += 1

    return max_overlap, border_count / len(boxes), overlap_events


def occlusion_label(
    object_count: int,
    max_overlap: float,
    border_fraction: float,
    overlap_events: int,
    partial_overlap: float,
    heavy_overlap: float,
) -> str:
    if object_count == 0:
        return "no_target"
    if max_overlap >= heavy_overlap or overlap_events >= 2:
        return "heavy"
    if max_overlap >= partial_overlap or border_fraction > 0:
        return "partial"
    return "clear"


def load_label_map(dataset_root: str) -> Dict[Tuple[str, str], object]:
    result = {}
    for dataset_name in DATASETS:
        dataset = RGBTDetectionDataset(dataset_root, dataset_name, "test", 416, 0, "rgbt", False)
        for _, _, label_path, stem in dataset.samples:
            result[(dataset.dataset_name, stem)] = read_yolo_labels(label_path)
    return result


def write_rows(path: Path, rows: Iterable[Dict[str, object]], fieldnames: List[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    metadata_path = Path(args.metadata_csv)
    output_path = Path(args.output) if args.output else metadata_path
    with metadata_path.open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
        fieldnames = list(reader.fieldnames or [])

    for field in ("occlusion_proxy_max_overlap", "occlusion_proxy_border_fraction", "occlusion_proxy_rule"):
        if field not in fieldnames:
            fieldnames.append(field)

    label_map = load_label_map(args.dataset_root)
    counts: Dict[str, int] = {}
    missing = []
    for row in rows:
        key = (str(row.get("dataset", "")).strip(), str(row.get("stem", "")).strip())
        labels = label_map.get(key)
        if labels is None:
            missing.append("/".join(key))
            continue
        max_overlap, border_fraction, overlap_events = box_statistics(labels, args.border_epsilon)
        label = occlusion_label(
            int(labels.shape[0]),
            max_overlap,
            border_fraction,
            overlap_events,
            args.partial_overlap,
            args.heavy_overlap,
        )
        row["occlusion"] = label
        row["occlusion_proxy_max_overlap"] = f"{max_overlap:.6f}"
        row["occlusion_proxy_border_fraction"] = f"{border_fraction:.6f}"
        row["occlusion_proxy_rule"] = "bbox_overlap_and_border_proxy"
        source = str(row.get("annotation_source", "")).strip()
        if "occlusion_bbox_proxy" not in source:
            row["annotation_source"] = ";".join(item for item in (source, "occlusion_bbox_proxy") if item)
        counts[label] = counts.get(label, 0) + 1

    if missing:
        raise RuntimeError(f"No labels found for {len(missing)} metadata rows; first entries: {missing[:5]}")
    if output_path == metadata_path:
        backup = metadata_path.with_suffix(metadata_path.suffix + ".pre_occlusion")
        shutil.copy2(metadata_path, backup)
        print(f"backup={backup}")
    write_rows(output_path, rows, fieldnames)
    print(f"output={output_path}")
    print("distribution=" + ", ".join(f"{key}:{counts[key]}" for key in sorted(counts)))
    print("annotation_type=proxy (not human ground truth)")


if __name__ == "__main__":
    main()
