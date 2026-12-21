import csv
import sys
import time
from pathlib import Path

import torch

sys.path.append(str(Path(__file__).resolve().parents[1] / "OBR-DG_method"))

from obr_core import ExperimentConfig, TinyRGBTDetector, parse_args


def count_params(model):
    return sum(p.numel() for p in model.parameters()) / 1e6


def benchmark(model, device, image_size, repeats=50):
    model.eval().to(device)
    rgb = torch.randn(1, 3, image_size, image_size, device=device)
    tir = torch.randn(1, 3, image_size, image_size, device=device)
    with torch.no_grad():
        for _ in range(10):
            model(rgb, tir)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(repeats):
            model(rgb, tir)
        if device.type == "cuda":
            torch.cuda.synchronize()
    return repeats / max(1e-9, time.time() - t0)


if __name__ == "__main__":
    cfg = parse_args()
    device = torch.device(cfg.device if cfg.device == "cpu" or torch.cuda.is_available() else "cpu")
    rows = []
    for name, kwargs in [
        ("ICAFusion Source Only", {}),
        ("ICAFusion + MixStyle", {"use_mixstyle": True}),
        ("MCPDA Only", {}),
        ("OBR-DG 推理模型", {}),
    ]:
        model = TinyRGBTDetector(**kwargs)
        rows.append({
            "method": name,
            "params_M": count_params(model),
            "FPS": benchmark(model, device, cfg.image_size),
            "GFLOPs": "需要 thop/ptflops 可选依赖；当前脚本给参数量和实测 FPS",
        })
    out = Path(cfg.output_root) / "table6_complexity" / "table_results.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(out)
