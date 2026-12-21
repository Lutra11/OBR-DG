from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F


def labels_to_targets(labels: List[torch.Tensor], grid: int, device: torch.device) -> Dict[str, torch.Tensor]:
    bsz = len(labels)
    obj = torch.zeros((bsz, 1, grid, grid), device=device)
    box = torch.zeros((bsz, 4, grid, grid), device=device)
    for b, lab in enumerate(labels):
        if lab.numel() == 0:
            continue
        for row in lab.to(device):
            _, cx, cy, w, h = row
            gx = min(grid - 1, max(0, int(cx.item() * grid)))
            gy = min(grid - 1, max(0, int(cy.item() * grid)))
            obj[b, 0, gy, gx] = 1.0
            box[b, :, gy, gx] = torch.tensor([cx * grid - gx, cy * grid - gy, w, h], device=device)
    return {"obj": obj, "box": box}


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
