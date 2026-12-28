"""Scale-aware OBRC over P2 details, P3 fusion and P4 context."""

from typing import Dict

import torch
import torch.nn.functional as F

from .pedestrian import largeness, region_weights, smallness


def _gram(features, layers, image, masks):
    pooled = [masks @ features[layer][image].float().flatten(1).t() for layer in layers]
    # Object nodes followed by the same streams' local-background nodes.
    nodes = torch.cat(torch.stack(pooled, dim=1).chunk(2, dim=0), dim=1)
    nodes = F.normalize(F.layer_norm(nodes, nodes.shape[-1:]), dim=-1, eps=1e-6)
    return nodes @ nodes.transpose(1, 2)


def _level_loss(student, teacher, layers, image, labels, bg_eta, use_object, use_background):
    height, width = student[layers[0]].shape[-2:]
    masks, valid = region_weights(labels, height, width, 1.5)
    obj, ring = valid.chunk(2)
    gs = _gram(student, layers, image, masks)
    with torch.no_grad():
        gt = _gram(teacher, layers, image, masks)
    n = len(layers)
    pairs = [(a, b) for a in range(n) for b in range(a + 1, n)]
    edges = []
    if use_object:
        edges.extend((a, b, obj.float()) for a, b in pairs)
    if use_background:
        edges.extend((a, a + n, (obj & ring).float()) for a in range(n))
        if bg_eta > 0:
            edges.extend((a + n, b + n, ring.float() * bg_eta) for a, b in pairs)
    left, right, weights = zip(*edges)
    weight = torch.stack(weights, dim=1)
    error = F.smooth_l1_loss(gs[:, left, right], gt[:, left, right], beta=0.1, reduction="none")
    mass = weight.sum(1)
    return (error * weight).sum(1) / mass.clamp_min(1e-8), mass > 0


def relation_loss(
    student: Dict[int, torch.Tensor],
    teacher: Dict[int, torch.Tensor],
    targets: torch.Tensor,
    bg_eta: float,
    use_object: bool = True,
    use_background: bool = True,
    max_objects_per_image: int = 0,
    small_relation_gain: float = 0.0,
) -> torch.Tensor:
    """Use all people by default. A positive optional cap limits the loss, never the exclusion mask."""
    if not (use_object or use_background) or not targets.numel():
        return student[20].new_zeros((), dtype=torch.float32)
    has_detail = all(i in student and i in teacher for i in (2, 12))
    has_context = all(i in student and i in teacher for i in (6, 16, 21))
    sums, masses = [], []
    # FP32 is important for fractional areas and low-variance thermal features.
    with torch.cuda.amp.autocast(enabled=False):
        targets = targets.to(device=student[20].device, dtype=torch.float32)
        for image in range(student[20].shape[0]):
            labels = targets[targets[:, 0] == image, 1:6]
            if not labels.numel():
                continue
            wh = labels[:, 3:5]
            main, valid = _level_loss(student, teacher, (4, 14, 20), image, labels,
                                      bg_eta, use_object, use_background)
            # Blend levels first, then weight each person once across the batch.
            detail = smallness(wh)
            for enabled, layers, scale in ((has_detail, (2, 12), detail),
                                            (has_context, (6, 16, 21), largeness(wh))):
                if not enabled:
                    continue
                extra, extra_valid = _level_loss(student, teacher, layers, image, labels,
                                                 bg_eta, use_object, use_background)
                usable = extra_valid & (scale > 0)
                blend = torch.where(valid, 0.5 * scale, torch.ones_like(scale)) * usable
                main = main + blend * (extra - main)
                valid = valid | usable
            # Preserve the original weighting for P3-only and P2/P3 experiments.
            gain = small_relation_gain if has_context else 0.5
            weight = (1 + gain * detail) * valid
            if max_objects_per_image > 0:
                order = wh.prod(1).argsort()
                n = min(len(order), max_objects_per_image)
                chosen = order[((torch.arange(n, device=order.device) + 0.5) * len(order) / n).long()]
                main, weight = main[chosen], weight[chosen]
            sums.append((main * weight).sum())
            masses.append(weight.sum())
    if not sums:
        return student[20].new_zeros((), dtype=torch.float32)
    return torch.stack(sums).sum() / torch.stack(masses).sum().clamp_min(1)
