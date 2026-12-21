import argparse
from pathlib import Path
import statistics
import sys
from typing import Dict, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
from torch.utils.data import DataLoader, Dataset

from obr_dg.data import RGBTDetectionDataset, collate_fn
from obr_dg.engine.evaluator import evaluate_ap
from obr_dg.experiments._paper_common import parse_cfg
from obr_dg.experiments._v4_common import PROTOCOLS, RUNS_ROOT, display, find_checkpoint, load_checkpoint_model, write_csv, write_json


LOG_NAME = "23_log"
TABLE_NAME = "modality_robustness"
METHODS = ("source_only", "mixstyle", "mcpda", "object_relation", "obr_dg")
LABELS = {
    "source_only": "Source Only",
    "mixstyle": "MixStyle",
    "mcpda": "MCPDA",
    "object_relation": "Object Relation",
    "obr_dg": "OBR-DG",
}
CONDITIONS = (
    "clean",
    "rgb_brightness_050",
    "rgb_noise_005",
    "thermal_contrast_050",
    "thermal_noise_005",
    "rgb_missing",
    "thermal_missing",
    "misalignment_8px",
)


class PerturbedDataset(Dataset):
    def __init__(self, base: Dataset, condition: str, seed: int) -> None:
        self.base = base
        self.condition = condition
        self.seed = seed

    def __len__(self):
        return len(self.base)

    @staticmethod
    def _noise(tensor: torch.Tensor, sigma: float, seed: int) -> torch.Tensor:
        generator = torch.Generator().manual_seed(seed)
        noise = torch.randn(tensor.shape, generator=generator, dtype=tensor.dtype)
        return (tensor + noise * sigma).clamp(0, 1)

    @staticmethod
    def _shift(tensor: torch.Tensor, pixels: int) -> torch.Tensor:
        shifted = torch.roll(tensor, shifts=(pixels, pixels), dims=(-2, -1))
        shifted[..., :pixels, :] = 0
        shifted[..., :, :pixels] = 0
        return shifted

    def __getitem__(self, index: int):
        item = dict(self.base[index])
        rgb = item["rgb"].clone()
        tir = item["tir"].clone()
        if self.condition == "rgb_brightness_050":
            rgb = rgb * 0.5
        elif self.condition == "rgb_noise_005":
            rgb = self._noise(rgb, 0.05, self.seed + index)
        elif self.condition == "thermal_contrast_050":
            mean = tir.mean(dim=(-2, -1), keepdim=True)
            tir = ((tir - mean) * 0.5 + mean).clamp(0, 1)
        elif self.condition == "thermal_noise_005":
            tir = self._noise(tir, 0.05, self.seed + 100000 + index)
        elif self.condition == "rgb_missing":
            rgb.zero_()
        elif self.condition == "thermal_missing":
            tir.zero_()
        elif self.condition == "misalignment_8px":
            tir = self._shift(tir, min(8, tir.shape[-1] // 4))
        item["rgb"], item["tir"] = rgb, tir
        return item


def parse_extra_args():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--checkpoint-roots", default=f"{RUNS_ROOT / '11_log'},{RUNS_ROOT / '18_log'}")
    parser.add_argument("--methods", default=",".join(METHODS))
    return parser.parse_known_args()[0]


def mean(values: Sequence[float]):
    return statistics.fmean(values) if values else None


def main() -> None:
    cfg, seeds, _ = parse_cfg("V4 Table 14: modality corruption and misalignment robustness")
    extra = parse_extra_args()
    methods = [item.strip() for item in extra.methods.split(",") if item.strip()]
    roots = [Path(item.strip()) for item in extra.checkpoint_roots.split(",") if item.strip()]
    device = torch.device(cfg.device if cfg.device == "cpu" or torch.cuda.is_available() else "cpu")
    raw_rows = []

    for protocol, source, targets in PROTOCOLS:
        for seed in seeds:
            for method in methods:
                checkpoint = next((path for root in roots if (path := find_checkpoint(root, method, source, seed))), None)
                if checkpoint is None:
                    raw_rows.append({"Protocol": protocol, "Source": source, "Method": method, "Seed": seed, "Status": "checkpoint missing"})
                    continue
                model, _ = load_checkpoint_model(checkpoint, method, device)
                for target in targets:
                    base = RGBTDetectionDataset(cfg.dataset_root, target, "test", cfg.image_size, cfg.max_eval_samples, "rgbt", False)
                    for condition in CONDITIONS:
                        dataset = PerturbedDataset(base, condition, seed)
                        loader = DataLoader(dataset, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.workers, collate_fn=collate_fn)
                        metrics = evaluate_ap(model, loader, device, [0.5])
                        raw_rows.append(
                            {
                                "Protocol": protocol,
                                "Source": source,
                                "Target": target,
                                "Method": method,
                                "Seed": seed,
                                "Condition": condition,
                                "AP50": metrics["AP50"],
                                "Checkpoint": str(checkpoint),
                                "Status": "complete",
                            }
                        )

    table_rows = []
    for condition in CONDITIONS:
        row: Dict[str, object] = {"Condition": condition}
        for method in methods:
            values = [float(item["AP50"]) for item in raw_rows if item.get("Condition") == condition and item.get("Method") == method and isinstance(item.get("AP50"), (int, float))]
            row[LABELS.get(method, method)] = display(mean(values))
            if method == "obr_dg":
                clean = [float(item["AP50"]) for item in raw_rows if item.get("Condition") == "clean" and item.get("Method") == method and isinstance(item.get("AP50"), (int, float))]
                row["OBR-DG Drop vs Clean"] = display((mean(clean) - mean(values)) if clean and values else None)
        table_rows.append(row)

    out_dir = RUNS_ROOT / LOG_NAME / TABLE_NAME
    write_csv(raw_rows, out_dir / "raw_per_target.csv")
    write_csv(table_rows, out_dir / "table14_modality_robustness.csv")
    write_json(
        {"table": 14, "methods": methods, "conditions": list(CONDITIONS), "seeds": seeds, "checkpoint_roots": [str(path) for path in roots]},
        out_dir / "experiment_manifest.json",
    )


if __name__ == "__main__":
    main()
