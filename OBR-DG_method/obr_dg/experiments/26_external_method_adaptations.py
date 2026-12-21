import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys
from typing import Dict, List

import torch
import torch.nn as nn


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from obr_dg.config.defaults import ExperimentConfig
from obr_dg.engine.trainer import train_one
from obr_dg.experiments._paper_common import clone_cfg, parse_cfg
from obr_dg.experiments._v4_common import OTHER_METHOD_DIR, PROTOCOLS, RUNS_ROOT, canonical
from obr_dg.models import make_model


METHODS = ("swad", "single_dgod", "divalign", "c2former", "tfdet", "e2e_mfd", "m_specgene")
FIELDS = (
    "method",
    "detector",
    "source",
    "seed",
    "same_split",
    "source_AP50",
    "source_AP50:95",
    "LLVIP_AP50",
    "LLVIP_AP50:95",
    "CVC-14_AP50",
    "CVC-14_AP50:95",
    "FLIR-align-3class_AP50",
    "FLIR-align-3class_AP50:95",
    "Target Avg",
    "Target Worst",
    "params_m",
    "gflops",
    "train_seconds",
    "implementation",
    "source_repository",
)
REPOSITORIES = {
    "swad": "https://github.com/khanrc/swad",
    "single_dgod": "https://github.com/AmingWu/Single-DGOD",
    "divalign": "https://github.com/msohaildanish/DivAlign",
    "c2former": "https://github.com/yuanmaoxun/C2Former",
    "tfdet": "https://github.com/XueZ-phd/TFDet",
    "e2e_mfd": "https://github.com/icey-zhang/E2E-MFD-HOD",
    "m_specgene": "https://github.com/CalayZhou/M-SpecGene",
}


def parse_extra_args():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--methods", default=",".join(METHODS))
    parser.add_argument("--finalize", action="store_true")
    parser.add_argument("--force", action="store_true")
    return parser.parse_known_args()[0]


def parameters_m(model: nn.Module) -> float:
    return sum(parameter.numel() for parameter in model.parameters()) / 1e6


def conv_gflops(model: nn.Module, image_size: int) -> float:
    total = 0.0
    hooks = []

    def hook(module, _inputs, output):
        nonlocal total
        if not isinstance(output, torch.Tensor):
            return
        kernel_h, kernel_w = module.kernel_size
        in_channels = module.in_channels / module.groups
        total += output.numel() * in_channels * kernel_h * kernel_w * 2

    for module in model.modules():
        if isinstance(module, nn.Conv2d):
            hooks.append(module.register_forward_hook(hook))
    with torch.no_grad():
        dummy = torch.zeros(1, 3, image_size, image_size)
        model(dummy, dummy)
    for item in hooks:
        item.remove()
    return total / 1e9


def metrics_path(output_root: Path, table: str, method: str, source: str, seed: int) -> Path:
    return output_root / table / f"{method}_{canonical(source)}_seed{seed}" / "metrics.json"


def read_metrics(path: Path) -> Dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def dataset_metric(row: Dict[str, object], dataset: str, metric: str) -> object:
    name = canonical(dataset)
    key = f"source_{metric}" if canonical(str(row["source"])) == name else f"{name}_{metric}"
    return row.get(key, "待填")


def export_results(method: str, rows: List[Dict[str, object]], image_size: int) -> None:
    model = make_model(method, "rgbt", "tiny_rgbt").cpu().eval()
    params = parameters_m(model)
    gflops = conv_gflops(model, image_size)
    exported = []
    for row in sorted(rows, key=lambda item: (str(item["source"]), int(item["seed"]))):
        exported.append(
            {
                "method": method,
                "detector": "Tiny RGBT unified adaptation",
                "source": row["source"],
                "seed": row["seed"],
                "same_split": "yes",
                "source_AP50": row.get("source_AP50", "待填"),
                "source_AP50:95": row.get("source_AP50:95", "待填"),
                "LLVIP_AP50": dataset_metric(row, "LLVIP", "AP50"),
                "LLVIP_AP50:95": dataset_metric(row, "LLVIP", "AP50:95"),
                "CVC-14_AP50": dataset_metric(row, "CVC-14", "AP50"),
                "CVC-14_AP50:95": dataset_metric(row, "CVC-14", "AP50:95"),
                "FLIR-align-3class_AP50": dataset_metric(row, "FLIR-align-3class", "AP50"),
                "FLIR-align-3class_AP50:95": dataset_metric(row, "FLIR-align-3class", "AP50:95"),
                "Target Avg": row.get("Target Avg", "待填"),
                "Target Worst": row.get("Target Worst", "待填"),
                "params_m": round(params, 6),
                "gflops": round(gflops, 6),
                "train_seconds": row.get("train_seconds", "待填"),
                "implementation": "unified_detector_adaptation",
                "source_repository": REPOSITORIES[method],
            }
        )
    path = OTHER_METHOD_DIR / method / "results.csv"
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(exported)
    print(f"exported {len(exported)} rows: {path}", flush=True)


def finalize(cfg: ExperimentConfig, seeds: List[int]) -> None:
    experiments = Path(__file__).resolve().parent
    common = [
        "--dataset-root", cfg.dataset_root,
        "--device", cfg.device,
        "--epochs", str(cfg.epochs),
        "--batch-size", str(cfg.batch_size),
        "--image-size", str(cfg.image_size),
        "--workers", str(cfg.workers),
        "--seeds", ",".join(str(seed) for seed in seeds),
    ]
    commands = [
        [sys.executable, str(experiments / "18_public_dg_baselines.py"), *common, "--skip-training", "--require-external"],
        [sys.executable, str(experiments / "19_rgbt_external_comparison.py"), "--seeds", ",".join(str(seed) for seed in seeds), "--strict"],
        [
            sys.executable,
            str(experiments / "21_statistical_significance.py"),
            "--metrics-roots",
            f"{RUNS_ROOT / '18_log'},{RUNS_ROOT / '11_log'}",
            "--reference",
            "obr_dg",
            "--bootstrap",
            "10000",
            "--strict-pairs",
        ],
    ]
    for command in commands:
        print("FINALIZE " + subprocess.list2cmdline(command), flush=True)
        subprocess.run(command, check=True)


def main() -> None:
    cfg, seeds, _ = parse_cfg("External method adaptations on the unified detector")
    extra = parse_extra_args()
    methods = [item.strip() for item in extra.methods.split(",") if item.strip()]
    unknown = sorted(set(methods) - set(METHODS))
    if unknown:
        raise ValueError(f"Unsupported external adaptations: {unknown}")

    output_root = RUNS_ROOT / "26_log"
    all_rows: Dict[str, List[Dict[str, object]]] = {method: [] for method in methods}
    total = len(PROTOCOLS) * len(seeds) * len(methods)
    step = 0
    for protocol, source, targets in PROTOCOLS:
        table = f"external_adaptations/{protocol.lower().replace(' ', '_')}"
        for seed in seeds:
            for method in methods:
                step += 1
                path = metrics_path(output_root, table, method, source, seed)
                if path.exists() and not extra.force:
                    print(f"SKIP {step}/{total} existing={path}", flush=True)
                    metrics = read_metrics(path)
                else:
                    print(f"RUN {step}/{total} method={method} protocol={protocol} source={source} seed={seed}", flush=True)
                    local_cfg = clone_cfg(
                        cfg,
                        output_root=str(output_root),
                        table=table,
                        method=method,
                        source=source,
                        targets=",".join(targets),
                        seed=seed,
                    )
                    metrics = train_one(local_cfg)
                all_rows[method].append(metrics)

    expected = len(PROTOCOLS) * len(seeds)
    for method, rows in all_rows.items():
        if len(rows) != expected:
            raise RuntimeError(f"{method}: expected {expected} result rows, found {len(rows)}")
        export_results(method, rows, cfg.image_size)
    if extra.finalize:
        finalize(cfg, seeds)


if __name__ == "__main__":
    main()
