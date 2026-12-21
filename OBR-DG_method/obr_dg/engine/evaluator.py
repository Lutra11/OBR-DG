from typing import Dict, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader

from obr_dg.data import RGBTDetectionDataset, collate_fn
from obr_dg.utils.boxes import box_iou, nms, yolo_to_xyxy


def decode_predictions(pred: torch.Tensor, conf_thres: float = 0.01, max_det: int = 100):
    bsz, _, h, w = pred.shape
    obj = pred[:, 0].sigmoid()
    box = pred[:, 1:5].sigmoid()
    cls = pred[:, 5].sigmoid()
    outputs = []
    for bi in range(bsz):
        score = obj[bi] * cls[bi]
        ys, xs = (score > conf_thres).nonzero(as_tuple=True)
        if ys.numel() == 0:
            outputs.append(torch.zeros((0, 5), device=pred.device))
            continue
        scores = score[ys, xs]
        order = scores.argsort(descending=True)[:max_det]
        ys, xs, scores = ys[order], xs[order], scores[order]
        offsets = box[bi, :, ys, xs].T
        cx = (xs.float() + offsets[:, 0]) / w
        cy = (ys.float() + offsets[:, 1]) / h
        bw = offsets[:, 2].clamp(1e-4, 1.0)
        bh = offsets[:, 3].clamp(1e-4, 1.0)
        xyxy = torch.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2, scores], dim=1).clamp(0, 1)
        outputs.append(nms(xyxy, 0.5))
    return outputs


def average_precision(rec: np.ndarray, prec: np.ndarray) -> float:
    mrec = np.concatenate(([0.0], rec, [1.0]))
    mpre = np.concatenate(([1.0], prec, [0.0]))
    mpre = np.maximum.accumulate(mpre[::-1])[::-1]
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def evaluate_ap(model: torch.nn.Module, loader: DataLoader, device: torch.device, iou_thresholds: Sequence[float]) -> Dict[str, float]:
    model.eval()
    stats = {thr: {"scores": [], "tp": [], "n_gt": 0} for thr in iou_thresholds}
    with torch.no_grad():
        for batch in loader:
            pred, _ = model(batch["rgb"].to(device), batch["tir"].to(device))
            detections = decode_predictions(pred)
            for det, labels in zip(detections, batch["labels"]):
                gt = yolo_to_xyxy(labels.to(device))
                # Reuse the same best-GT matches across thresholds. Keep the first
                # qualifying detection in score order for each GT, as before.
                scores = det[:, 4].tolist()
                if scores and gt.shape[0]:
                    best_iou, best_idx = box_iou(det[:, :4], gt).max(dim=1)
                    overlaps = best_iou.cpu().numpy()
                    indices = best_idx.cpu().numpy()
                for thr in iou_thresholds:
                    stats[thr]["n_gt"] += gt.shape[0]
                    stats[thr]["scores"].extend(scores)
                    tp = np.zeros(len(scores), dtype=np.int64)
                    if scores and gt.shape[0]:
                        candidates = np.flatnonzero(overlaps >= thr)
                        first = np.unique(indices[candidates], return_index=True)[1]
                        tp[candidates[first]] = 1
                    stats[thr]["tp"].extend(tp.tolist())
    results = {}
    aps = []
    for thr, row in stats.items():
        if row["n_gt"] == 0 or not row["scores"]:
            ap = 0.0
        else:
            order = np.argsort(-np.array(row["scores"]))
            tp = np.array(row["tp"])[order]
            fp = 1 - tp
            rec = np.cumsum(tp) / max(1, row["n_gt"])
            prec = np.cumsum(tp) / np.maximum(1, np.cumsum(tp) + np.cumsum(fp))
            ap = average_precision(rec, prec)
        results[f"AP{int(thr * 100)}"] = ap * 100
        aps.append(ap)
    results["AP50:95"] = float(np.mean(aps) * 100) if aps else 0.0
    return results


def evaluate_dataset(model, cfg, dataset_name: str, split: str, device: torch.device, mode: str) -> Dict[str, float]:
    try:
        ds = RGBTDetectionDataset(cfg.dataset_root, dataset_name, split, cfg.image_size, cfg.max_eval_samples, mode, False)
    except Exception:
        ds = RGBTDetectionDataset(cfg.dataset_root, dataset_name, "val", cfg.image_size, cfg.max_eval_samples, mode, False)
    loader = DataLoader(ds, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.workers, collate_fn=collate_fn)
    thresholds = [0.5] + [x / 100 for x in range(55, 100, 5)]
    return evaluate_ap(model, loader, device, thresholds)
