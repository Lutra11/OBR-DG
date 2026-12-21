import argparse
from pathlib import Path
import sys
from typing import Dict, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from PIL import Image, ImageDraw
import torch
import torch.nn.functional as F

from obr_dg.data import RGBTDetectionDataset
from obr_dg.engine.evaluator import decode_predictions
from obr_dg.experiments._paper_common import clone_cfg, experiment_log_dir, log_run_event, parse_cfg, write_json
from obr_dg.methods.obrc import roi_pool_one
from obr_dg.models import make_model
from obr_dg.utils.boxes import yolo_to_xyxy


FIGURE_NAME = "final_visualization_detection_and_relation"
LOG_NAME = "16_log"
METHOD_SPECS = (
    ("source_only", "Source Only"),
    ("mcpda", "MCPDA"),
    ("object_relation", "Object Relation"),
    ("obr_dg", "Final Method"),
)


def parse_extra_args():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--target-dataset", default="cvc")
    parser.add_argument("--split", default="test")
    parser.add_argument("--num-samples", type=int, default=4)
    parser.add_argument("--conf-thres", type=float, default=0.01)
    parser.add_argument("--max-det", type=int, default=5)
    parser.add_argument("--fallback-topk", type=int, default=3)
    parser.add_argument("--checkpoint-root", default=str(Path(__file__).resolve().parents[1] / "runs" / "11_log"))
    parser.add_argument("--fallback-checkpoint-root", default=r"E:\OBR-DG\process\results")
    return parser.parse_known_args()[0]


def tensor_to_pil(tensor: torch.Tensor) -> Image.Image:
    tensor = tensor.detach().cpu().clamp(0, 1)
    if tensor.ndim == 3:
        tensor = tensor.permute(1, 2, 0)
    return Image.fromarray((tensor.numpy() * 255).astype("uint8")).convert("RGB")


def draw_boxes(image: Image.Image, boxes: torch.Tensor, color: Tuple[int, int, int], label: str = "", scores: Optional[torch.Tensor] = None) -> None:
    draw = ImageDraw.Draw(image)
    width, height = image.size
    if boxes.numel() == 0:
        return
    boxes = boxes.detach().cpu()
    scores = scores.detach().cpu() if scores is not None else None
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


def find_checkpoint(root: Path, fallback_root: Path, method: str, seed: int) -> Optional[Path]:
    roots = [root, fallback_root]
    preferred_tables = ["final_main_table", "object_relation_ablation", "table5_consistency_comparison", "table1_protocol_a_main"]
    sources = ["LLVIP", "FLIR-align-3class"]
    for base in roots:
        for table in preferred_tables:
            for source in sources:
                matches = sorted((base / table).rglob(f"{method}_{source}_seed{seed}/model.pt")) if (base / table).exists() else []
                if matches:
                    return matches[0]
    for base in roots:
        matches = sorted(base.rglob(f"{method}_*seed{seed}/model.pt")) if base.exists() else []
        if matches:
            return matches[0]
    return None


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


def relation_matrix(features: Dict[str, torch.Tensor], labels, bg_eta: float = 0.05) -> Optional[torch.Tensor]:
    if labels.numel() == 0:
        return None
    row = labels[0]
    _, cx, cy, w, h = row.to(features["fused"].device)
    obj_nodes, bg_nodes = [], []
    for key in ["rgb", "tir", "fused"]:
        feat = features[key][0:1]
        obj = roi_pool_one(feat, cx, cy, w, h, expand=1.0)
        bg = roi_pool_one(feat, cx, cy, w, h, expand=1.5) - obj
        obj_nodes.append(obj)
        bg_nodes.append(bg)
    nodes = obj_nodes + bg_nodes
    min_dim = min(node.numel() for node in nodes)
    nodes = torch.stack([node[:min_dim] for node in nodes], dim=0)
    nodes = F.normalize(F.layer_norm(nodes, nodes.shape[-1:]), dim=-1)
    matrix = nodes @ nodes.t()
    weight = torch.zeros_like(matrix)
    for p, q in [(0, 1), (0, 2), (1, 2), (0, 3), (1, 4), (2, 5)]:
        weight[p, q] = weight[q, p] = 1.0
    for p, q in [(3, 4), (3, 5), (4, 5)]:
        weight[p, q] = weight[q, p] = bg_eta
    return (matrix * weight).detach().cpu()


def draw_relation_heatmap(matrix: Optional[torch.Tensor], size: Tuple[int, int]) -> Image.Image:
    image = Image.new("RGB", size, (255, 255, 255))
    draw = ImageDraw.Draw(image)
    labels = ["Ro", "To", "Fo", "Rb", "Tb", "Fb"]
    if matrix is None:
        draw.text((8, 8), "No GT object", fill=(160, 0, 0))
        return image
    margin_left, margin_top = 30, 26
    grid = min(size[0] - margin_left - 8, size[1] - margin_top - 8)
    cell = max(8, grid // 6)
    values = matrix.clamp(-1, 1)
    for i in range(6):
        draw.text((margin_left + i * cell + 4, 8), labels[i], fill=(0, 0, 0))
        draw.text((4, margin_top + i * cell + 4), labels[i], fill=(0, 0, 0))
        for j in range(6):
            v = float(values[i, j])
            red = int(255 * max(v, 0))
            blue = int(255 * max(-v, 0))
            base = 245 - int(120 * abs(v))
            color = (max(base, red), base, max(base, blue))
            x1 = margin_left + j * cell
            y1 = margin_top + i * cell
            draw.rectangle([x1, y1, x1 + cell - 1, y1 + cell - 1], fill=color, outline=(220, 220, 220))
    draw.text((8, size[1] - 18), "Final relation graph", fill=(0, 0, 0))
    return image


def main() -> None:
    cfg, _, _ = parse_cfg("Final Visualization: detection results and target relation graph")
    extra = parse_extra_args()
    device = torch.device(cfg.device if cfg.device == "cpu" or torch.cuda.is_available() else "cpu")
    cfg = clone_cfg(cfg, max_eval_samples=extra.num_samples)
    dataset = load_dataset(cfg, extra.target_dataset, extra.split, extra.num_samples)
    log_dir = experiment_log_dir(LOG_NAME)
    out_dir = log_dir / FIGURE_NAME
    out_dir.mkdir(parents=True, exist_ok=True)
    log_run_event(LOG_NAME, f"start visualization dataset={dataset.dataset_name}/{dataset.split} samples={len(dataset)} device={device}")

    models = {}
    checkpoints = {}
    for method, label in METHOD_SPECS:
        ckpt = find_checkpoint(Path(extra.checkpoint_root), Path(extra.fallback_checkpoint_root), method, cfg.seed)
        checkpoints[label] = str(ckpt) if ckpt else ""
        if ckpt:
            models[label] = load_model(method, ckpt, device)
            log_run_event(LOG_NAME, f"loaded {label} checkpoint={ckpt}")
        else:
            log_run_event(LOG_NAME, f"missing checkpoint for {label}")

    cell_size = (cfg.image_size, cfg.image_size)
    header_h = 28
    columns = ["Visible + GT", "Thermal + GT", "Source Only", "MCPDA", "Object Relation", "Final Method", "Relation Graph"]
    sheet = Image.new("RGB", (cell_size[0] * len(columns), (cell_size[1] + header_h) * len(dataset)), (255, 255, 255))
    draw = ImageDraw.Draw(sheet)

    for row_idx in range(len(dataset)):
        sample = dataset[row_idx]
        rgb = sample["clean_rgb"].unsqueeze(0).to(device)
        tir = sample["clean_tir"].unsqueeze(0).to(device)
        gt = yolo_to_xyxy(sample["labels"])
        row_y = row_idx * (cell_size[1] + header_h)
        for col_idx, title in enumerate(columns):
            x = col_idx * cell_size[0]
            draw.rectangle([x, row_y, x + cell_size[0], row_y + header_h], fill=(235, 235, 235))
            draw.text((x + 6, row_y + 7), f"{sample['stem']} | {title}", fill=(0, 0, 0))

        visible = tensor_to_pil(sample["clean_rgb"])
        draw_boxes(visible, gt, (0, 160, 0), "GT")
        sheet.paste(visible, (0, row_y + header_h))
        thermal = tensor_to_pil(sample["clean_tir"])
        draw_boxes(thermal, gt, (0, 160, 0), "GT")
        sheet.paste(thermal, (cell_size[0], row_y + header_h))

        final_features = None
        for col_idx, label in enumerate(["Source Only", "MCPDA", "Object Relation", "Final Method"], start=2):
            if label not in models:
                panel = Image.new("RGB", cell_size, (245, 245, 245))
                ImageDraw.Draw(panel).text((8, 8), "checkpoint missing", fill=(160, 0, 0))
            else:
                with torch.no_grad():
                    pred, features = models[label](rgb, tir)
                if label == "Final Method":
                    final_features = features
                det = decode_predictions(pred, conf_thres=extra.conf_thres, max_det=extra.max_det)[0].detach().cpu()
                if det.numel() == 0 and extra.fallback_topk > 0:
                    det = decode_predictions(pred, conf_thres=0.0, max_det=extra.fallback_topk)[0].detach().cpu()
                panel = tensor_to_pil(sample["clean_rgb"])
                draw_boxes(panel, gt, (0, 160, 0), "GT")
                draw_boxes(panel, det[:, :4] if det.numel() else det, (220, 0, 0), "Pred", det[:, 4] if det.numel() else None)
            sheet.paste(panel, (col_idx * cell_size[0], row_y + header_h))

        matrix = relation_matrix(final_features, sample["labels"], bg_eta=0.05) if final_features is not None else None
        heatmap = draw_relation_heatmap(matrix, cell_size)
        sheet.paste(heatmap, (6 * cell_size[0], row_y + header_h))

    out_path = out_dir / f"{FIGURE_NAME}.png"
    sheet.save(out_path)
    write_json(
        {
            "figure": FIGURE_NAME,
            "dataset": dataset.dataset_name,
            "split": dataset.split,
            "num_samples": len(dataset),
            "checkpoints": checkpoints,
            "output": str(out_path),
        },
        out_dir / "figure_manifest.json",
    )
    log_run_event(LOG_NAME, f"wrote figure path={out_path}")


if __name__ == "__main__":
    main()
