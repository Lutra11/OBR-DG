import argparse
import csv
from dataclasses import asdict
from pathlib import Path
import statistics
import sys
import time
from typing import Dict, List, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from obr_dg.data import RGBTDetectionDataset, collate_fn
from obr_dg.engine.evaluator import evaluate_ap
from obr_dg.experiments._paper_common import clone_cfg, collect_result_rows, parse_cfg, run_grid, target_avg
from obr_dg.experiments._v4_common import find_checkpoint, load_checkpoint_model, read_external_results, write_csv, write_json
from obr_dg.experiments.final_design import FINAL_RUNS_ROOT, LABELS, PROTOCOLS, display, mean, result_root, select, std
from obr_dg.models import make_model


class IndexSubset(Dataset):
    def __init__(self, base: Dataset, indices: Sequence[int]) -> None:
        self.base = base
        self.indices = list(indices)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int):
        return self.base[self.indices[index]]


def parse_extra_args():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--tables", default="11,12,13,14")
    parser.add_argument("--metadata-csv", default="")
    parser.add_argument("--checkpoint-roots", default=str(FINAL_RUNS_ROOT))
    parser.add_argument("--fps-warmup", type=int, default=10)
    parser.add_argument("--fps-runs", type=int, default=50)
    args, _ = parser.parse_known_args()
    args.tables = {int(item.strip()) for item in args.tables.split(",") if item.strip()}
    args.checkpoint_roots = [Path(item.strip()) for item in args.checkpoint_roots.split(",") if item.strip()]
    return args


def read_metadata(path: str) -> Dict[str, Dict[str, str]]:
    if not path or not Path(path).exists():
        return {}
    with Path(path).open("r", newline="", encoding="utf-8-sig") as handle:
        return {row["stem"]: row for row in csv.DictReader(handle) if row.get("stem")}


def checkpoint_for(roots: Sequence[Path], method: str, source: str, seed: int) -> Path | None:
    return next((path for root in roots if (path := find_checkpoint(root, method, source, seed, "icafusion"))), None)


def evaluate_indices(model, dataset, indices: Sequence[int], cfg, device) -> float | None:
    if not indices:
        return None
    loader = DataLoader(IndexSubset(dataset, indices), batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.workers, collate_fn=collate_fn)
    return evaluate_ap(model, loader, device, [0.5]).get("AP50")


def run_table11(cfg, seeds, extra, device) -> None:
    methods = ("source_only", "augmix", "divalign", "mcpda", "obr_dg")
    metadata = read_metadata(extra.metadata_csv)
    output = []
    for method in methods:
        values: Dict[str, List[float]] = {"CVC-Day": [], "CVC-Night": [], "FLIR-Day": [], "FLIR-Night": []}
        for seed in seeds:
            checkpoint = checkpoint_for(extra.checkpoint_roots, method, "llvip", seed)
            if checkpoint is None:
                continue
            model, _ = load_checkpoint_model(checkpoint, method, device)
            for target, prefix in (("cvc", "CVC"), ("flir", "FLIR")):
                dataset = RGBTDetectionDataset(cfg.dataset_root, target, "test", cfg.image_size, cfg.max_eval_samples, "rgbt", False)
                for light in ("day", "night"):
                    indices = [index for index, sample in enumerate(dataset.samples) if metadata.get(sample[3], {}).get("light", "").strip().lower() == light]
                    value = evaluate_indices(model, dataset, indices, cfg, device)
                    if value is not None:
                        values[f"{prefix}-{light.title()}"].append(value)
        output.append({"Method": LABELS.get(method, method), **{f"{key} AP50": display(mean(items)) for key, items in values.items()}, "Status": "complete" if all(values.values()) else "待填"})
    out = result_root(11, "day_night")
    write_csv(output, out / "table11_day_night.csv")
    write_json({"metadata_csv": extra.metadata_csv, "required_column": "light=day/night", "methods": list(methods), "seeds": seeds}, out / "experiment_manifest.json")


def scale_groups(dataset: RGBTDetectionDataset, image_size: int) -> Dict[str, List[int]]:
    groups = {"Small": [], "Medium": [], "Large": []}
    small = (32 / image_size) ** 2
    medium = (96 / image_size) ** 2
    for index in range(len(dataset)):
        labels = dataset[index]["labels"]
        areas = (labels[:, 3] * labels[:, 4]).tolist() if labels.numel() else []
        area = statistics.median(areas) if areas else 0.0
        groups["Small" if area < small else "Medium" if area < medium else "Large"].append(index)
    return groups


def run_table12(cfg, seeds, extra, device) -> None:
    methods = ("source_only", "divalign", "mcpda", "obr_dg")
    datasets = [RGBTDetectionDataset(cfg.dataset_root, target, "test", cfg.image_size, cfg.max_eval_samples, "rgbt", False) for target in ("cvc", "flir")]
    groups = [scale_groups(dataset, cfg.image_size) for dataset in datasets]
    output = []
    for method in methods:
        values: Dict[str, List[float]] = {"Small": [], "Medium": [], "Large": [], "Overall": []}
        for seed in seeds:
            checkpoint = checkpoint_for(extra.checkpoint_roots, method, "llvip", seed)
            if checkpoint is None:
                continue
            model, _ = load_checkpoint_model(checkpoint, method, device)
            for dataset, local_groups in zip(datasets, groups):
                for scale, indices in local_groups.items():
                    value = evaluate_indices(model, dataset, indices, cfg, device)
                    if value is not None:
                        values[scale].append(value)
                overall = evaluate_indices(model, dataset, list(range(len(dataset))), cfg, device)
                if overall is not None:
                    values["Overall"].append(overall)
        output.append({"Method": LABELS.get(method, method), **{f"{key} AP50": display(mean(items)) for key, items in values.items()}, "Status": "complete" if all(values.values()) else "待填"})
    out = result_root(12, "scale")
    write_csv(output, out / "table12_scale.csv")
    write_json({"area_thresholds": {"small": "area < (32/image_size)^2", "medium": "area < (96/image_size)^2", "large": "otherwise"}, "methods": list(methods), "seeds": seeds}, out / "experiment_manifest.json")


def run_table13(cfg, seeds, skip_training: bool) -> None:
    integrated = ("source_only", "mcpda", "obr_dg")
    rows = []
    for protocol, source, targets in PROTOCOLS:
        table = f"table_13_stability/{protocol.lower().replace(' ', '_')}"
        run_grid(cfg, integrated, source, ",".join(targets), table, seeds, skip_training, "32_log")
        rows.extend(collect_result_rows(str(FINAL_RUNS_ROOT), table))
    rows.extend(read_external_results(("divalign",)))
    output = []
    for protocol, source, targets in PROTOCOLS:
        methods = ("source_only", "divalign", "mcpda", "obr_dg") if protocol == "Protocol A" else ("source_only", "mcpda", "obr_dg")
        for method in methods:
            chosen = select(rows, method, source)
            per_seed = {int(row["seed"]): target_avg(row, targets) for row in chosen if isinstance(row.get("seed"), int) and target_avg(row, targets) is not None}
            values = [per_seed.get(seed) for seed in seeds]
            output.append({
                "Protocol": protocol[-1],
                "Method": LABELS.get(method, method),
                **{f"Seed {seed}": display(per_seed.get(seed)) for seed in seeds},
                "Mean": display(mean(values)),
                "Std": display(std(values)),
                "Finished Runs": len(per_seed),
            })
    out = result_root(13, "stability")
    write_csv(output, out / "table13_three_seed_stability.csv")
    write_json({"methods": list(integrated) + ["divalign"], "seeds": seeds, "metric": "Target Avg"}, out / "experiment_manifest.json")


def parameters_m(model: nn.Module) -> float:
    return sum(parameter.numel() for parameter in model.parameters()) / 1e6


def conv_gflops(model: nn.Module, image_size: int, device: torch.device) -> float:
    flops = 0

    def hook(module: nn.Conv2d, _, output):
        nonlocal flops
        kh, kw = module.kernel_size
        flops += output.numel() * (module.in_channels // module.groups) * kh * kw * 2

    handles = [module.register_forward_hook(hook) for module in model.modules() if isinstance(module, nn.Conv2d)]
    model.eval()
    with torch.no_grad():
        x = torch.randn(1, 3, image_size, image_size, device=device)
        model(x, x)
    for handle in handles:
        handle.remove()
    return flops / 1e9


def measure_fps(model: nn.Module, cfg, device, warmup: int, runs: int) -> float:
    model.eval()
    rgb = torch.randn(cfg.batch_size, 3, cfg.image_size, cfg.image_size, device=device)
    tir = torch.randn_like(rgb)
    with torch.no_grad():
        for _ in range(warmup):
            model(rgb, tir)
        if device.type == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(runs):
            model(rgb, tir)
        if device.type == "cuda":
            torch.cuda.synchronize()
    return cfg.batch_size * runs / max(time.perf_counter() - start, 1e-9)


def run_table14(cfg, extra, device) -> None:
    model = make_model("source_only", "rgbt", "icafusion").to(device)
    params = parameters_m(model)
    gflops = conv_gflops(model, cfg.image_size, device)
    fps = measure_fps(model, cfg, device, extra.fps_warmup, extra.fps_runs)
    training_rows = collect_result_rows(str(FINAL_RUNS_ROOT), "table_13_stability")
    source_times = [float(row["train_seconds"]) / max(1, int(row.get("epochs", cfg.epochs))) for row in training_rows if row.get("method") == "source_only" and isinstance(row.get("train_seconds"), (int, float))]
    obr_times = [float(row["train_seconds"]) / max(1, int(row.get("epochs", cfg.epochs))) for row in training_rows if row.get("method") == "obr_dg" and isinstance(row.get("train_seconds"), (int, float))]
    external = read_external_results(("divalign",))
    div_params = mean(float(row["params_m"]) for row in external if isinstance(row.get("params_m"), (int, float)))
    div_gflops = mean(float(row["gflops"]) for row in external if isinstance(row.get("gflops"), (int, float)))
    output = [
        {"Method": "ICAFusion Source Only", "Params (M)": round(params, 3), "GFLOPs": round(gflops, 3), "FPS": round(fps, 3), "Training Memory (GB)": "待填", "Training Time / Epoch (s)": display(mean(source_times))},
        {"Method": "DivAlign", "Params (M)": display(div_params), "GFLOPs": display(div_gflops), "FPS": "待填", "Training Memory (GB)": "待填", "Training Time / Epoch (s)": "待填"},
        {"Method": "OBR-DG Training", "Params (M)": round(params * 2, 3), "GFLOPs": "N/A", "FPS": "N/A", "Training Memory (GB)": "待填", "Training Time / Epoch (s)": display(mean(obr_times))},
        {"Method": "OBR-DG Inference", "Params (M)": round(params, 3), "GFLOPs": round(gflops, 3), "FPS": round(fps, 3), "Training Memory (GB)": "N/A", "Training Time / Epoch (s)": "N/A"},
    ]
    out = result_root(14, "complexity")
    write_csv(output, out / "table14_computational_cost.csv")
    write_json({"detector": "icafusion", "image_size": cfg.image_size, "batch_size": cfg.batch_size, "device": str(device), "inference_modules_removed": ["EMA teacher", "MCPDA", "GT-guided node extraction", "relation graph", "relation loss"]}, out / "experiment_manifest.json")


def main() -> None:
    cfg, seeds, skip_training = parse_cfg("Final Tables 11-14: further analyses")
    extra = parse_extra_args()
    cfg = clone_cfg(cfg, detector="icafusion", output_root=str(FINAL_RUNS_ROOT), bg_eta=0.25, relation_graph="full")
    device = torch.device(cfg.device if cfg.device == "cpu" or torch.cuda.is_available() else "cpu")
    if 11 in extra.tables:
        run_table11(cfg, seeds, extra, device)
    if 12 in extra.tables:
        run_table12(cfg, seeds, extra, device)
    if 13 in extra.tables:
        run_table13(cfg, seeds, skip_training)
    if 14 in extra.tables:
        run_table14(cfg, extra, device)
    write_json({"cfg": asdict(cfg), "tables": sorted(extra.tables), "seeds": seeds, "skip_training": skip_training}, FINAL_RUNS_ROOT / "tables_11_14_manifest.json")


if __name__ == "__main__":
    main()
