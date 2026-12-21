from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F

from obr_dg.methods.pedestrian import smallness


def labels_to_targets(labels: List[torch.Tensor], grid: int, device: torch.device) -> Dict[str, torch.Tensor]:
    # Labels arrive on the CPU. Build both maps together before transferring to GPU.
    targets = torch.zeros((len(labels), 5, grid, grid), dtype=torch.float32)
    for b, lab in enumerate(labels):
        if not lab.numel():
            continue
        for _, cx, cy, w, h in lab.tolist():
            if not (0 <= cx <= 1 and 0 <= cy <= 1 and 0 < w <= 1 and 0 < h <= 1):
                continue
            gx, gy = min(grid - 1, int(cx * grid)), min(grid - 1, int(cy * grid))
            targets[b, :, gy, gx] = torch.tensor((1.0, cx * grid - gx, cy * grid - gy, w, h))
    targets = targets.to(device)
    return {"obj": targets[:, :1], "box": targets[:, 1:]}


def _box_overlap(pred: torch.Tensor, target: torch.Tensor, grid: int):
    """Aligned IoU and GIoU in cell units. The common grid origin cancels out."""
    pc, tc = pred[:, :2], target[:, :2]
    ph, th = pred[:, 2:] * (grid / 2), target[:, 2:] * (grid / 2)
    p1, p2, t1, t2 = pc - ph, pc + ph, tc - th, tc + th
    inter = (torch.minimum(p2, t2) - torch.maximum(p1, t1)).clamp_min(0).prod(1)
    union = 4 * (ph.prod(1) + th.prod(1)) - inter
    outer = (torch.maximum(p2, t2) - torch.minimum(p1, t1)).prod(1)
    iou = inter / union.clamp_min(1e-7)
    return iou, iou - (outer - union) / outer.clamp_min(1e-7)


def pedestrian_loss(pred: torch.Tensor, labels: List[torch.Tensor]) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Single-class detection with focal objectness and localization-aware ranking."""
    batch, _, grid, _ = pred.shape
    targets = labels_to_targets(labels, grid, pred.device)
    obj = targets["obj"][:, 0]
    logits = pred[:, 0]
    bce = F.binary_cross_entropy_with_logits(logits, obj, reduction="none")
    focal = (logits.sigmoid() - obj).square()
    scale = smallness(targets["box"][:, 2:].permute(0, 2, 3, 1))
    weight = 1 + 0.5 * scale
    obj_loss = (bce * focal * (0.25 + obj * (weight - 0.25))).sum() / obj.sum().clamp_min(batch)

    positive = obj.bool()
    boxes = pred[:, 1:5].permute(0, 2, 3, 1)[positive].sigmoid()
    truth = targets["box"].permute(0, 2, 3, 1)[positive]
    iou, giou = _box_overlap(boxes, truth, grid)
    # Sum reductions keep empty images finite and preserve their background gradients.
    pos_weight = weight[positive]
    count = pos_weight.sum().clamp_min(1)
    offset = F.smooth_l1_loss(boxes[:, :2], truth[:, :2], beta=0.2, reduction="none").sum(1)
    box_loss = ((1 - giou + 0.25 * offset) * pos_weight).sum() / count
    quality = 0.25 + 0.75 * iou.detach().clamp(0, 1)
    cls_loss = F.binary_cross_entropy_with_logits(pred[:, 5][positive], quality, weight=pos_weight, reduction="sum") / count
    total = obj_loss + 2.0 * box_loss + 0.5 * cls_loss
    return total, {
        "loss_obj": float(obj_loss.detach()),
        "loss_box": float(box_loss.detach()),
        "loss_cls": float(cls_loss.detach()),
    }


def detection_loss(pred: torch.Tensor, labels: List[torch.Tensor]) -> Tuple[torch.Tensor, Dict[str, float]]:
    _, _, h, _ = pred.shape
    targets = labels_to_targets(labels, h, pred.device)
    obj_logits = pred[:, 0:1]
    box_raw = pred[:, 1:5].sigmoid()
    cls_logits = pred[:, 5:6]
    obj_loss = F.binary_cross_entropy_with_logits(obj_logits, targets["obj"])
    pos = targets["obj"].expand_as(box_raw) > 0
    if pos.any():
        box_loss = F.smooth_l1_loss(box_raw[pos], targets["box"][pos])
        cls_loss = F.binary_cross_entropy_with_logits(
            cls_logits[targets["obj"] > 0],
            torch.ones_like(cls_logits[targets["obj"] > 0]),
        )
    else:
        box_loss = obj_logits.sum() * 0.0
        cls_loss = obj_logits.sum() * 0.0
    total = obj_loss + 5.0 * box_loss + cls_loss
    return total, {
        "loss_obj": float(obj_loss.detach()),
        "loss_box": float(box_loss.detach()),
        "loss_cls": float(cls_loss.detach()),
    }
