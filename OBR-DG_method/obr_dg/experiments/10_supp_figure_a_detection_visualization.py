import argparse
from pathlib import Path
import sys
from typing import Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from PIL import Image, ImageDraw
import torch

from obr_dg.data import RGBTDetectionDataset
from obr_dg.engine.evaluator import decode_predictions
from obr_dg.experiments._paper_common import clone_cfg, experiment_log_dir, log_run_event, parse_cfg, write_json
from obr_dg.models import make_model
from obr_dg.utils.boxes import yolo_to_xyxy


FIGURE_NAME = "supplement_figure_a_detection_visualization"
LOG_NAME = "10_log"
METHODS = (
    ("source_only", "Source Only"),
    ("mcpda", "MCPDA"),
    ("object_relation", "Object Relation"),
    ("obr_dg", "OBR-DG"),
)


def parse_extra_args():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--target-dataset", default="cvc")
    parser.add_argument("--split", default="test")
    parser.add_argument("--num-samples", type=int, default=4)
    parser.add_argument("--conf-thres", type=float, default=0.01)
    parser.add_argument("--max-det", type=int, default=5)
    parser.add_argument("--fallback-topk", type=int, default=3)
    parser.add_argument("--checkpoint-root", default=r"E:\OBR-DG\process\results")
    return parser.parse_known_args()[0]


def tensor_to_pil(tensor: torch.Tensor) -> Image.Image:
    tensor = tensor.detach().cpu().clamp(0, 1)
    if tensor.ndim == 3:
        tensor = tensor.permute(1, 2, 0)
    array = (tensor.numpy() * 255).astype("uint8")
    return Image.fromarray(array).convert("RGB")


def draw_boxes(image: Image.Image, boxes: torch.Tensor, color: Tuple[int, int, int], label: str = "", scores: Optional[torch.Tensor] = None) -> None:
    draw = ImageDraw.Draw(image)
    width, height = image.size
    if boxes.numel() == 0:
        return
    boxes = boxes.detach().cpu()
    if scores is not None:
        scores = scores.detach().cpu()
    for index, box in enumerate(boxes):
        x1, y1, x2, y2 = box[:4].tolist()
        coords = [x1 * width, y1 * height, x2 * width, y2 * height]
        draw.rectangle(coords, outline=color, width=2)
        text = label
        if scores is not None and index < len(scores):
            text = f"{label} {float(scores[index]):.2f}".strip()
        if text:
            tx, ty = coords[0] + 2, max(0, coords[1] - 14)
            draw.rectangle([tx - 1, ty, tx + max(48, 7 * len(text)), ty + 13], fill=(255, 255, 255))
            draw.text((tx, ty), text, fill=color)


def find_checkpoint(root: Path, method: str, seed: int) -> Optional[Path]:
    preferred_tables = [
        "table5_consistency_comparison",
        "table4_module_ablation",
        "table1_protocol_a_main",
        "supplement_table_a_multiseed_stability",
        "supplement_table_c_bg_eta_ablation",
    ]
    source_names = ["LLVIP", "FLIR-align-3class"]
    for table in preferred_tables:
        for source in source_names:
            path = root / table / f"{method}_{source}_seed{seed}" / "model.pt"
            if path.exists():
                return path
    matches = sorted(root.rglob(f"{method}_*seed{seed}/model.pt"))
    return matches[0] if matches else None


def load_model(method: str, checkpoint: Path, device: torch.device):
    state = torch.load(checkpoint, map_location=device)
    cfg = state.get("cfg", {}) if isinstance(state, dict) else {}
    model = make_model(method, "rgbt", str(cfg.get("detector", "icafusion"))).to(device)
    model.load_state_dict(state["model"] if isinstance(state, dict) and "model" in state else state)
    model.eval()
    return model


def load_dataset(cfg, dataset_name: str, split: str, num_samples: int):
    try:
        return RGBTDetectionDataset(cfg.dataset_root, dataset_name, split, cfg.image_size, num_samples, "rgbt", False)
    except Exception:
        return RGBTDetectionDataset(cfg.dataset_root, dataset_name, "val", cfg.image_size, num_samples, "rgbt", False)


def draw_empty_cell(size: Tuple[int, int], title: str, message: str) -> Image.Image:
    image = Image.new("RGB", size, (245, 245, 245))
    draw = ImageDraw.Draw(image)
    draw.text((8, 8), title, fill=(0, 0, 0))
    draw.text((8, 30), message, fill=(160, 0, 0))
    return image


def main() -> None:
    cfg, _, _ = parse_cfg("Supplement Figure A: detection visualization")
    extra = parse_extra_args()
    log_dir = experiment_log_dir(LOG_NAME)
    out_dir = log_dir / FIGURE_NAME
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(cfg.device if cfg.device == "cpu" or torch.cuda.is_available() else "cpu")
    cfg = clone_cfg(cfg, max_eval_samples=extra.num_samples)
    dataset = load_dataset(cfg, extra.target_dataset, extra.split, extra.num_samples)
    checkpoint_root = Path(extra.checkpoint_root)
    log_run_event(LOG_NAME, f"start figure dataset={dataset.dataset_name}/{dataset.split} samples={len(dataset)} device={device}")

    models: Dict[str, object] = {}
    checkpoints: Dict[str, str] = {}
    for method, _ in METHODS:
        checkpoint = find_checkpoint(checkpoint_root, method, cfg.seed)
        if checkpoint:
            models[method] = load_model(method, checkpoint, device)
            checkpoints[method] = str(checkpoint)
            log_run_event(LOG_NAME, f"loaded method={method} checkpoint={checkpoint}")
        else:
            checkpoints[method] = ""
            log_run_event(LOG_NAME, f"missing checkpoint method={method} seed={cfg.seed}")

    columns = [("rgb", "Visible + GT"), ("tir", "Thermal + GT")] + list(METHODS)
    cell_size = (cfg.image_size, cfg.image_size)
    header_h = 28
    sheet = Image.new("RGB", (cell_size[0] * len(columns), (cell_size[1] + header_h) * len(dataset)), (255, 255, 255))
    draw = ImageDraw.Draw(sheet)

    for row_idx in range(len(dataset)):
        sample = dataset[row_idx]
        rgb = sample["clean_rgb"].unsqueeze(0).to(device)
        tir = sample["clean_tir"].unsqueeze(0).to(device)
        gt = yolo_to_xyxy(sample["labels"])
        row_y = row_idx * (cell_size[1] + header_h)

        for col_idx, (_, title) in enumerate(columns):
            x = col_idx * cell_size[0]
            draw.rectangle([x, row_y, x + cell_size[0], row_y + header_h], fill=(235, 235, 235))
            draw.text((x + 6, row_y + 7), f"{sample['stem']} | {title}", fill=(0, 0, 0))

        visible = tensor_to_pil(sample["clean_rgb"])
        draw_boxes(visible, gt, (0, 160, 0), "GT")
        sheet.paste(visible, (0, row_y + header_h))

        thermal = tensor_to_pil(sample["clean_tir"])
        draw_boxes(thermal, gt, (0, 160, 0), "GT")
        sheet.paste(thermal, (cell_size[0], row_y + header_h))

        for method_idx, (method, label) in enumerate(METHODS, start=2):
            if method not in models:
                panel = draw_empty_cell(cell_size, label, "checkpoint not found")
            else:
                with torch.no_grad():
                    pred, _ = models[method](rgb, tir)
                det = decode_predictions(pred, conf_thres=extra.conf_thres, max_det=extra.max_det)[0].detach().cpu()
                if det.numel() == 0 and extra.fallback_topk > 0:
                    det = decode_predictions(pred, conf_thres=0.0, max_det=extra.fallback_topk)[0].detach().cpu()
                panel = tensor_to_pil(sample["clean_rgb"])
                draw_boxes(panel, gt, (0, 160, 0), "GT")
                draw_boxes(panel, det[:, :4] if det.numel() else det, (220, 0, 0), "Pred", det[:, 4] if det.numel() else None)
            sheet.paste(panel, (method_idx * cell_size[0], row_y + header_h))

    out_path = out_dir / f"{FIGURE_NAME}.png"
    sheet.save(out_path)
    write_json(
        {
            "figure": FIGURE_NAME,
            "dataset": dataset.dataset_name,
            "split": dataset.split,
            "num_samples": len(dataset),
            "conf_thres": extra.conf_thres,
            "max_det": extra.max_det,
            "fallback_topk": extra.fallback_topk,
            "checkpoints": checkpoints,
            "output": str(out_path),
        },
        out_dir / "figure_manifest.json",
    )
    log_run_event(LOG_NAME, f"wrote figure path={out_path}")


if __name__ == "__main__":
    main()
