import argparse
import csv
from pathlib import Path
import sys
from typing import Dict, List

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
from PIL import Image, ImageFilter, ImageOps

from obr_dg.data.rgbt_dataset import RGBTDetectionDataset, read_yolo_labels


DATASETS = ("LLVIP", "CVC-14", "FLIR-align-3class")


def parse_args():
    parser = argparse.ArgumentParser(description="Build reviewable subgroup metadata from objective image statistics")
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--output", default="")
    parser.add_argument("--image-size", type=int, default=416)
    parser.add_argument("--max-samples", type=int, default=0, help="Per-dataset limit for smoke tests; 0 uses all test samples")
    parser.add_argument("--light-threshold", type=float, default=0.25)
    parser.add_argument("--crowded-min", type=int, default=6)
    parser.add_argument("--moderate-min", type=int, default=3)
    parser.add_argument("--alignment-poor-max", type=float, default=0.10)
    parser.add_argument("--alignment-good-min", type=float, default=0.25)
    return parser.parse_args()


def edge_correlation(visible_path: Path, infrared_path: Path) -> float:
    arrays = []
    for path in (visible_path, infrared_path):
        with Image.open(path) as image:
            edge = ImageOps.grayscale(image).resize((128, 128)).filter(ImageFilter.FIND_EDGES)
            array = np.asarray(edge, dtype=np.float32).reshape(-1)
            array = (array - float(array.mean())) / max(float(array.std()), 1e-6)
            arrays.append(array)
    return float(np.mean(arrays[0] * arrays[1]))


def visible_brightness(path: Path) -> float:
    with Image.open(path) as image:
        gray = ImageOps.grayscale(image).resize((128, 128))
        return float(np.asarray(gray, dtype=np.float32).mean() / 255.0)


def crowding_label(count: int, moderate_min: int, crowded_min: int) -> str:
    if count == 0:
        return "empty"
    if count < moderate_min:
        return "sparse"
    if count < crowded_min:
        return "moderate"
    return "crowded"


def alignment_label(score: float, poor_max: float, good_min: float) -> str:
    if score < poor_max:
        return "poor"
    if score < good_min:
        return "fair"
    return "good"


def main() -> None:
    args = parse_args()
    output = Path(args.output) if args.output else Path(args.dataset_root) / "subgroup_metadata_auto.csv"
    rows: List[Dict[str, object]] = []
    for dataset_name in DATASETS:
        dataset = RGBTDetectionDataset(args.dataset_root, dataset_name, "test", args.image_size, args.max_samples, "rgbt", False)
        for visible_path, infrared_path, label_path, stem in dataset.samples:
            brightness = visible_brightness(visible_path)
            alignment = edge_correlation(visible_path, infrared_path)
            object_count = int(read_yolo_labels(label_path).shape[0])
            rows.append(
                {
                    "dataset": dataset.dataset_name,
                    "stem": stem,
                    "light": "night" if brightness < args.light_threshold else "day",
                    "occlusion": "",
                    "crowding": crowding_label(object_count, args.moderate_min, args.crowded_min),
                    "alignment_quality": alignment_label(alignment, args.alignment_poor_max, args.alignment_good_min),
                    "visible_brightness": round(brightness, 6),
                    "alignment_score": round(alignment, 6),
                    "object_count": object_count,
                    "annotation_source": "automatic_heuristic_review_required",
                }
            )
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else ["dataset", "stem"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} rows to {output}")
    print("Review light/alignment labels and manually annotate occlusion before using them in the manuscript.")


if __name__ == "__main__":
    main()
