import argparse
import json
import sys
from argparse import Namespace
from pathlib import Path

import torch
import yaml

from obr_dg.formal import FORMAL_IMAGE_SIZE, FORMAL_SEED
from obr_dg.formal.protocol import prepare_protocols
from obr_dg.full_v4 import FULL_V4
from obr_dg.modules.ema_teacher import FULL_LAYERS, FUSION_LAYERS, ema_teacher_forward, enable_balanced_pooling


PROJECT_ROOT = Path(__file__).resolve().parents[2]
OFFICIAL_ROOT = PROJECT_ROOT / "third_party" / "ICAFusion"
if str(OFFICIAL_ROOT) not in sys.path:
    sys.path.insert(0, str(OFFICIAL_ROOT))

from models.yolo_test import Model  # noqa: E402
from obr_dg_bridge import FeatureCapture, augment_inputs, relation_loss  # noqa: E402
from utils.datasets import create_dataloader_rgb_ir  # noqa: E402
from utils.general import init_seeds, non_max_suppression  # noqa: E402
from utils.loss import ComputeLoss  # noqa: E402
from utils.torch_utils import ModelEMA, intersect_dicts  # noqa: E402


def load_pretrained(model: Model, weights: Path) -> int:
    checkpoint = torch.load(str(weights), map_location="cpu")
    source = intersect_dicts(checkpoint["model"].float().state_dict(), model.state_dict(), exclude=("anchor",))
    transferred = dict(source)
    destination = model.state_dict()
    for key, value in source.items():
        parts = key.split(".")
        if len(parts) > 2 and parts[0] == "model" and parts[1].isdigit() and 0 <= int(parts[1]) <= 9:
            parts[1] = str(int(parts[1]) + 10)
            twin_key = ".".join(parts)
            if twin_key in destination and destination[twin_key].shape == value.shape:
                transferred[twin_key] = value
    model.load_state_dict(transferred, strict=False)
    return len(transferred)


def first_items(source: Path, destination: Path, count: int = 2) -> None:
    lines = [line for line in source.read_text(encoding="utf-8").splitlines() if line.strip()][:count]
    destination.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="One-batch official ICAFusion forward/loss/backward/NMS smoke test")
    parser.add_argument("--dataset-root", default=r"E:\OBR-DG\dataset")
    parser.add_argument("--work-root", default=str(PROJECT_ROOT.parent.parent / "tmp_official_smoke"))
    parser.add_argument("--weights", default=str(PROJECT_ROOT.parent.parent / "weights" / "yolov5l.pt"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=1)
    args = parser.parse_args()
    if args.batch_size < 1:
        raise ValueError("--batch-size must be positive")

    init_seeds(FORMAL_SEED, deterministic=True)
    work_root = Path(args.work_root).resolve()
    protocol_root = work_root / "protocols"
    prepare_protocols(args.dataset_root, str(protocol_root))
    tiny_root = work_root / "tiny"
    tiny_root.mkdir(parents=True, exist_ok=True)
    for name in ("train_rgb", "train_ir"):
        first_items(protocol_root / "protocol_a" / f"{name}.txt", tiny_root / f"{name}.txt", max(2, args.batch_size))

    requested_device = f"cuda:{args.device}" if args.device.isdigit() else args.device
    device = torch.device(requested_device if requested_device == "cpu" or torch.cuda.is_available() else "cpu")
    cfg = OFFICIAL_ROOT / "models" / "transformer" / "yolov5l_Transfusion_LLVIP.yaml"
    model = Model(str(cfg), ch=3, nc=1).to(device)
    transferred = load_pretrained(model, Path(args.weights))
    with (OFFICIAL_ROOT / "data" / "hyp.scratch.yaml").open("r", encoding="utf-8") as stream:
        hyp = yaml.safe_load(stream)
    hyp["box"] *= 1.0
    hyp["cls"] *= 1.0 / 80.0
    hyp["obj"] *= 1.0
    hyp["label_smoothing"] = 0.0
    model.nc = 1
    hyp.update(FULL_V4)
    model.hyp = hyp
    model.gr = 1.0
    model.names = ["person"]
    model.train()

    opt = Namespace(single_cls=False, class_id=0, workers=0, world_size=1, quad=False)
    loader, dataset = create_dataloader_rgb_ir(
        str(tiny_root / "train_rgb.txt"),
        str(tiny_root / "train_ir.txt"),
        FORMAL_IMAGE_SIZE,
        args.batch_size,
        int(model.stride.max()),
        opt,
        hyp=hyp,
        augment=False,
        workers=0,
        prefix="smoke: ",
    )
    images, targets, _, _ = next(iter(loader))
    images = images.to(device).float() / 255.0
    from obr_dg.modules.mcpda import paired_zoom
    images, targets = paired_zoom(images, targets)
    targets = targets.to(device)
    rgb, infrared = images[:, :3], images[:, 3:]

    enable_balanced_pooling(model)
    ema = ModelEMA(model)
    student_capture = FeatureCapture(model, FULL_LAYERS)
    teacher_capture = FeatureCapture(ema.ema, FULL_LAYERS)
    student_rgb, student_ir, _ = augment_inputs("obr_dg", rgb, infrared)
    prediction = model(student_rgb, student_ir)
    detection_loss, loss_items = ComputeLoss(model)(prediction, targets)
    ema_teacher_forward(ema.ema, teacher_capture, rgb, infrared)
    for capture in (student_capture, teacher_capture):
        if set(capture.features) != set(FULL_LAYERS):
            raise RuntimeError("Missing P2/P3/P4 relation features")
    if any(getattr(ema.ema.model[i], "relation_view", False) for i in FUSION_LAYERS):
        raise RuntimeError("Teacher is still using training interpolation after relation extraction")
    auxiliary = relation_loss(student_capture.features, teacher_capture.features, targets, 0.25,
                              small_relation_gain=hyp["small_relation_gain"])
    total = detection_loss + 0.1 * auxiliary * images.shape[0]
    total.backward()
    for i in FUSION_LAYERS:
        block = model.model[i]
        params = (block.pos_emb_vis, block.pos_emb_ir, block.vis_coefficient.w1,
                  block.vis_coefficient.w2, block.ir_coefficient.w1, block.ir_coefficient.w2)
        if any(p.grad is None for p in params):
            raise RuntimeError(f"Missing gradient for fusion block {i}")
    student_capture.close()
    teacher_capture.close()
    finite_gradients = all(parameter.grad is None or torch.isfinite(parameter.grad).all() for parameter in model.parameters())

    model.eval()
    with torch.no_grad():
        decoded, _, _ = model(rgb, infrared)
        detections = non_max_suppression(decoded, conf_thres=0.001, iou_thres=0.6)
    report = {
        "status": "PASS" if finite_gradients else "FAIL",
        "device": str(device),
        "official_model_parameters": sum(parameter.numel() for parameter in model.parameters()),
        "pretrained_state_items": transferred,
        "dataset_samples": len(dataset),
        "batch_size": int(images.shape[0]),
        "targets_in_batch": int(targets.shape[0]),
        "detection_levels": [list(level.shape) for level in prediction],
        "loss_items": [float(value) for value in loss_items.detach().cpu()],
        "relation_loss": float(auxiliary.detach().cpu()),
        "finite_gradients": bool(finite_gradients),
        "nms_output_count": int(detections[0].shape[0]),
    }
    report_path = work_root / "official_smoke_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    if not finite_gradients:
        raise RuntimeError("Non-finite gradients in official smoke test")


if __name__ == "__main__":
    main()
