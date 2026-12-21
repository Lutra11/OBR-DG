import argparse
import sys
import time
from pathlib import Path
from typing import Dict, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
import torch.nn as nn

from obr_dg.config.defaults import ExperimentConfig
from obr_dg.experiments._paper_common import (
    aggregate_by_method,
    collect_result_rows,
    experiment_log_dir,
    log_run_event,
    method_label,
    parse_cfg,
    rounded,
    tee_to_log,
    write_table_with_log,
)
from obr_dg.models import make_model


TABLE_NAME = "table6_complexity_inference_overhead"
LOG_NAME = "6_log"
SOURCE_TABLES = (
    "table1_protocol_a_main",
    "table4_module_ablation",
    "table5_consistency_comparison",
)
METHODS = ("source_only", "mixstyle", "mcpda", "obr_dg")


def count_parameters(model: nn.Module) -> float:
    return sum(param.numel() for param in model.parameters()) / 1e6


def profile_conv_gflops(model: nn.Module, image_size: int, device: torch.device) -> float:
    flops = 0

    def hook(module: nn.Conv2d, inputs, output):
        nonlocal flops
        batch = output.shape[0]
        out_channels = output.shape[1]
        out_h = output.shape[2]
        out_w = output.shape[3]
        kernel_h, kernel_w = module.kernel_size
        in_channels = module.in_channels // module.groups
        flops += batch * out_channels * out_h * out_w * in_channels * kernel_h * kernel_w * 2

    handles = [module.register_forward_hook(hook) for module in model.modules() if isinstance(module, nn.Conv2d)]
    model.eval()
    rgb = torch.randn(1, 3, image_size, image_size, device=device)
    tir = torch.randn(1, 3, image_size, image_size, device=device)
    with torch.no_grad():
        model(rgb, tir)
    for handle in handles:
        handle.remove()
    return flops / 1e9


def measure_fps(model: nn.Module, cfg: ExperimentConfig, device: torch.device, warmup: int, runs: int) -> float:
    model.eval()
    rgb = torch.randn(cfg.batch_size, 3, cfg.image_size, cfg.image_size, device=device)
    tir = torch.randn(cfg.batch_size, 3, cfg.image_size, cfg.image_size, device=device)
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
    elapsed = max(time.perf_counter() - start, 1e-9)
    return cfg.batch_size * runs / elapsed


def collect_training_rows(output_root: str) -> Dict[str, Dict[str, object]]:
    rows = []
    for table in SOURCE_TABLES:
        rows.extend(collect_result_rows(output_root, table))
    return aggregate_by_method(rows)


def train_seconds_per_epoch(rows_by_method: Dict[str, Dict[str, object]], method: str, cfg: ExperimentConfig) -> Optional[float]:
    row = rows_by_method.get(method)
    if not row:
        return None
    seconds = row.get("train_seconds")
    if not isinstance(seconds, (int, float)):
        return None
    return float(seconds) / max(1, cfg.epochs)


def main() -> None:
    cfg, _, _ = parse_cfg("Table 6: inference complexity and training overhead")
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--fps-warmup", type=int, default=10)
    parser.add_argument("--fps-runs", type=int, default=50)
    extra, _ = parser.parse_known_args()

    device = torch.device(cfg.device if cfg.device == "cpu" or torch.cuda.is_available() else "cpu")
    log_run_event(LOG_NAME, f"start complexity profiling device={device} image_size={cfg.image_size} batch_size={cfg.batch_size}")
    training_rows = collect_training_rows(cfg.output_root)
    log_run_event(LOG_NAME, f"loaded training metrics for methods={len(training_rows)}")

    rows = []
    for step, method in enumerate(METHODS, start=1):
        log_path = experiment_log_dir(LOG_NAME) / f"step{step:02d}_{method}_profile.log"
        log_run_event(LOG_NAME, f"start step={step} method={method} log={log_path}")
        with tee_to_log(log_path):
            print(f"method={method}")
            print(f"device={device}")
            print(f"detector={cfg.detector}")
            print(f"image_size={cfg.image_size}")
            print(f"batch_size={cfg.batch_size}")
            model = make_model(method, "rgbt", cfg.detector).to(device)
            params_m = count_parameters(model)
            gflops = profile_conv_gflops(model, cfg.image_size, device)
            fps = measure_fps(model, cfg, device, extra.fps_warmup, extra.fps_runs)
            print(f"params_m={params_m}")
            print(f"gflops={gflops}")
            print(f"fps={fps}")
        log_run_event(LOG_NAME, f"finish step={step} method={method}")
        label = "OBR-DG Inference Model" if method == "obr_dg" else method_label(method)
        rows.append(
            {
                "Method": label,
                "Inference Params (M)": rounded(params_m),
                "GFLOPs": rounded(gflops),
                "FPS": rounded(fps),
                "Training Time / Epoch (s)": rounded(train_seconds_per_epoch(training_rows, method, cfg)),
                "Peak Memory (MB)": "--",
            }
        )

    rows.insert(
        -1,
        {
            "Method": "OBR-DG Training State",
            "Inference Params (M)": "N/A",
            "GFLOPs": "N/A",
            "FPS": "N/A",
            "Training Time / Epoch (s)": rounded(train_seconds_per_epoch(training_rows, "obr_dg", cfg)),
            "Peak Memory (MB)": "--",
        },
    )

    out_dir = Path(cfg.output_root) / TABLE_NAME
    write_table_with_log(rows, out_dir / "manuscript_table6_complexity_inference_overhead.csv", LOG_NAME)


if __name__ == "__main__":
    main()
