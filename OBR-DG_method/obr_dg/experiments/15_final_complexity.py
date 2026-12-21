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
from obr_dg.experiments._paper_common import collect_result_rows, experiment_log_dir, log_run_event, parse_cfg, rounded, tee_to_log, write_json, write_table_with_log
from obr_dg.models import make_model


TABLE_NAME = "final_complexity"
LOG_NAME = "15_log"
METHOD_SPECS = (
    ("source_only", "Source Only"),
    ("obr_dg", "Final Method"),
)


def parse_extra_args():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--fps-warmup", type=int, default=10)
    parser.add_argument("--fps-runs", type=int, default=50)
    parser.add_argument("--training-metrics-root", default=str(Path(__file__).resolve().parents[1] / "runs" / "11_log"))
    return parser.parse_known_args()[0]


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


def _mean(values: Sequence[float]):
    return statistics.fmean(values) if values else None


def training_seconds_per_epoch(rows: Sequence[Dict[str, object]], method: str, cfg: ExperimentConfig):
    values = []
    for row in rows:
        if row.get("method") == method and isinstance(row.get("train_seconds"), (int, float)):
            values.append(float(row["train_seconds"]) / max(1, cfg.epochs))
    return _mean(values)


def main() -> None:
    cfg, _, _ = parse_cfg("Final Complexity")
    extra = parse_extra_args()
    device = torch.device(cfg.device if cfg.device == "cpu" or torch.cuda.is_available() else "cpu")
    log_run_event(LOG_NAME, f"start complexity device={device} image_size={cfg.image_size} batch_size={cfg.batch_size}")
    training_rows = collect_result_rows(extra.training_metrics_root, "final_main_table")
    if not training_rows:
        training_rows = collect_result_rows(str(Path(extra.training_metrics_root)), "object_relation_ablation")
    log_run_event(LOG_NAME, f"loaded training metrics rows={len(training_rows)} root={extra.training_metrics_root}")

    table_rows = []
    for step, (method, label) in enumerate(METHOD_SPECS, start=1):
        log_path = experiment_log_dir(LOG_NAME) / f"step{step:02d}_{label.lower().replace(' ', '_')}_profile.log"
        log_run_event(LOG_NAME, f"START step={step}/{len(METHOD_SPECS)} method={label} log={log_path}")
        with tee_to_log(log_path):
            print(f"detector={cfg.detector}", flush=True)
            model = make_model(method, "rgbt", cfg.detector).to(device)
            params_m = count_parameters(model)
            gflops = profile_conv_gflops(model, cfg.image_size, device)
            fps = measure_fps(model, cfg, device, extra.fps_warmup, extra.fps_runs)
            print(f"method={label}", flush=True)
            print(f"params_m={params_m}", flush=True)
            print(f"gflops={gflops}", flush=True)
            print(f"fps={fps}", flush=True)
        log_run_event(LOG_NAME, f"FINISH step={step}/{len(METHOD_SPECS)} method={label}")
        table_rows.append(
            {
                "Method": label,
                "Inference Params (M)": rounded(params_m),
                "GFLOPs": rounded(gflops),
                "FPS": rounded(fps),
                "Training Time / Epoch (s)": rounded(training_seconds_per_epoch(training_rows, method, cfg)),
                "Peak Memory (MB)": "--",
            }
        )

    out_dir = experiment_log_dir(LOG_NAME) / TABLE_NAME
    write_table_with_log(table_rows, out_dir / "final_complexity.csv", LOG_NAME)
    write_json(
        {
            "table": TABLE_NAME,
            "training_metrics_root": extra.training_metrics_root,
            "image_size": cfg.image_size,
            "batch_size": cfg.batch_size,
            "device": str(device),
        },
        out_dir / "experiment_manifest.json",
    )


if __name__ == "__main__":
    main()
