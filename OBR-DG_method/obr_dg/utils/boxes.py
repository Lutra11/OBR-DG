import torch


def yolo_to_xyxy(labels: torch.Tensor) -> torch.Tensor:
    if labels.numel() == 0:
        return torch.zeros((0, 4), dtype=torch.float32, device=labels.device)
    cx, cy, w, h = labels[:, 1], labels[:, 2], labels[:, 3], labels[:, 4]
    return torch.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], dim=1).clamp(0, 1)


def box_iou(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    if a.numel() == 0 or b.numel() == 0:
        return torch.zeros((a.shape[0], b.shape[0]), device=a.device)
    lt = torch.max(a[:, None, :2], b[:, :2])
    rb = torch.min(a[:, None, 2:], b[:, 2:])
    wh = (rb - lt).clamp(min=0)
    inter = wh[:, :, 0] * wh[:, :, 1]
    area_a = ((a[:, 2] - a[:, 0]).clamp(min=0) * (a[:, 3] - a[:, 1]).clamp(min=0))[:, None]
    area_b = ((b[:, 2] - b[:, 0]).clamp(min=0) * (b[:, 3] - b[:, 1]).clamp(min=0))[None, :]
    return inter / (area_a + area_b - inter + 1e-7)


def nms(boxes: torch.Tensor, iou_thres: float = 0.5) -> torch.Tensor:
    if boxes.numel() == 0:
        return boxes
    order = boxes[:, 4].argsort(descending=True)
    keep = []
    while order.numel() > 0:
        i = order[0]
        keep.append(i)
        if order.numel() == 1:
            break
        ious = box_iou(boxes[i : i + 1, :4], boxes[order[1:], :4]).squeeze(0)
        order = order[1:][ious <= iou_thres]
    return boxes[torch.stack(keep)]
