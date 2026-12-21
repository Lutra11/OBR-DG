import argparse
from pathlib import Path
import statistics
import sys
import time
from typing import Dict, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
import torch.nn as nn

from obr_dg.config.defaults import ExperimentConfig
from obr_dg.experiments._paper_common import collect_result_rows, parse_cfg
from obr_dg.experiments._v4_common import RUNS_ROOT, display, mean, write_csv, write_json
from obr_dg.losses import detection_loss, pedestrian_loss
from obr_dg.methods import relation_loss
from obr_dg.models import make_model


LOG_NAME = "25_log"
TABLE_NAME = "extended_complexity"
METHODS = ("source_only", "mcpda", "object_relation", "obr_dg")


def parse_extra_args():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--fps-warmup", type=int, default=10)
    parser.add_argument("--fps-runs", type=int, default=50)
    parser.add_argument("--training-metrics-root", default=str(RUNS_ROOT / "11_log"))
    return parser.parse_known_args()[0]


def parameters_m(model: nn.Module) -> float:
    return sum(parameter.numel() for parameter in model.parameters()) / 1e6


def conv_gflops(model: nn.Module, image_size: int, device: torch.device) -> float:
    flops = 0

    def hook(module: nn.Conv2d, _, output):
        nonlocal flops
        kernel_h, kernel_w = module.kernel_size
        flops += output.numel() * (module.in_channels // module.groups) * kernel_h * kernel_w * 2

    handles = [module.register_forward_hook(hook) for module in model.modules() if isinstance(module, nn.Conv2d)]
    with torch.no_grad():
        model(torch.randn(1, 3, image_size, image_size, device=device), torch.randn(1, 3, image_size, image_size, device=device))
    for handle in handles:
        handle.remove()
    return flops / 1e9


def fps(model: nn.Module, cfg: ExperimentConfig, device: torch.device, warmup: int, runs: int) -> float:
    rgb = torch.randn(cfg.batch_size, 3, cfg.image_size, cfg.image_size, device=device)
    tir = torch.randn_like(rgb)
    model.eval()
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


def peak_training_memory(method: str, cfg: ExperimentConfig, device: torch.device):
    if device.type != "cuda":
        return None
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    student = make_model(method, "rgbt", cfg.detector).to(device).train()
    teacher = make_model(method, "rgbt", cfg.detector).to(device).eval()
    teacher.load_state_dict(student.state_dict())
    optimizer = torch.optim.AdamW(student.parameters(), lr=cfg.lr)
    rgb = torch.rand(cfg.batch_size, 3, cfg.image_size, cfg.image_size, device=device)
    tir = torch.rand_like(rgb)
    labels = [torch.tensor([[0.0, 0.5, 0.5, 0.2, 0.3]], device=device) for _ in range(cfg.batch_size)]
    pred, features = student(rgb, tir)
    criterion = pedestrian_loss if method == "obr_dg" else detection_loss
    loss, _ = criterion(pred, labels)
    if method in {"object_relation", "obr_dg"}:
        with torch.no_grad():
            _, teacher_features = teacher(rgb, tir)
        relation, _ = relation_loss(features, teacher_features, labels, cfg.bg_eta, True, method == "obr_dg",
                                    bg_expand=cfg.bg_expand)
        loss = loss + cfg.lambda_rel * relation
    loss.backward()
    optimizer.step()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
    del student, teacher, optimizer, rgb, tir, pred, features, loss
    torch.cuda.empty_cache()
    return peak


def main() -> None:
    cfg, _, _ = parse_cfg("V4 Table 18: accuracy, speed, training time, and peak memory")
    extra = parse_extra_args()
    device = torch.device(cfg.device if cfg.device == "cpu" or torch.cuda.is_available() else "cpu")
    training_rows = collect_result_rows(extra.training_metrics_root, "final_main_table")
    rows = []
    for method in METHODS:
        model = make_model(method, "rgbt", cfg.detector).to(device)
        method_metrics = [row for row in training_rows if row.get("method") == method]
        accuracy = mean(float(row["Target Avg"]) for row in method_metrics if isinstance(row.get("Target Avg"), (int, float)))
        epoch_seconds = mean(float(row["train_seconds"]) / max(1, cfg.epochs) for row in method_metrics if isinstance(row.get("train_seconds"), (int, float)))
        rows.append(
            {
                "Method": method,
                "Two-Protocol AP50 Mean": display(accuracy),
                "Params (M)": round(parameters_m(model), 3),
                "GFLOPs": round(conv_gflops(model, cfg.image_size, device), 3),
                "FPS": round(fps(model, cfg, device, extra.fps_warmup, extra.fps_runs), 3),
                "Train Seconds per Epoch": display(epoch_seconds),
                "Peak Training Memory (GB)": display(peak_training_memory(method, cfg, device)),
                "Inference Extra Module": "No",
                "Device": str(device),
            }
        )

    out_dir = RUNS_ROOT / LOG_NAME / TABLE_NAME
    write_csv(rows, out_dir / "table18_extended_complexity.csv")
    write_json(
        {
            "table": 18,
            "methods": list(METHODS),
            "image_size": cfg.image_size,
            "batch_size": cfg.batch_size,
            "device": str(device),
            "fps_warmup": extra.fps_warmup,
            "fps_runs": extra.fps_runs,
            "training_metrics_root": extra.training_metrics_root,
        },
        out_dir / "experiment_manifest.json",
    )


if __name__ == "__main__":
    main()
