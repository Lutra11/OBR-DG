import argparse
import json

import torch

from obr_dg.config.defaults import ExperimentConfig
from obr_dg.engine.evaluator import evaluate_dataset
from obr_dg.engine.trainer import resolve_mode
from obr_dg.models import make_model


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a trained OBR-DG checkpoint")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--dataset-root", default=r"E:\OBR-DG\dataset")
    parser.add_argument("--dataset", default="llvip")
    parser.add_argument("--split", default="test")
    parser.add_argument("--method", default="")
    parser.add_argument("--detector", default="")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--image-size", type=int)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu")
    ckpt_cfg = ckpt.get("cfg", {}) if isinstance(ckpt, dict) else {}
    detector = args.detector or str(ckpt_cfg.get("detector", "icafusion"))
    args.method = args.method or ckpt_cfg.get("method", "source_only")
    cfg = ExperimentConfig(
        dataset_root=args.dataset_root,
        method=args.method,
        detector=detector,
        batch_size=args.batch_size,
        image_size=args.image_size or ckpt_cfg.get("image_size", 416),
        workers=args.workers,
        device=args.device,
    )
    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")
    model = make_model(args.method, resolve_mode(args.method), detector, state_dict=ckpt["model"]).to(device)
    model.load_state_dict(ckpt["model"])
    metrics = evaluate_dataset(model, cfg, args.dataset, args.split, device, resolve_mode(args.method))
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
