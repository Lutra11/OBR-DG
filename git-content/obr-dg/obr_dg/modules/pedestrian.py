"""Source-only training helpers shared by the two RGB-T detectors."""

import random

import torch
import torch.nn.functional as F


def region_weights(labels: torch.Tensor, height: int, width: int, expand: float):
    """Fractional cell overlap for foreground, with all annotated people masked out of rings."""
    size = labels.new_tensor([width, height])
    center = labels[:, 1:3] * size
    half = labels[:, 3:5] * size / 2

    def coverage(radius):
        lo, hi = center - radius, center + radius
        x = torch.arange(width, device=labels.device, dtype=labels.dtype)
        y = torch.arange(height, device=labels.device, dtype=labels.dtype)
        dx = (torch.minimum(x + 1, hi[:, :1]) - torch.maximum(x, lo[:, :1])).clamp_min(0)
        dy = (torch.minimum(y + 1, hi[:, 1:]) - torch.maximum(y, lo[:, 1:])).clamp_min(0)
        return (dy[:, :, None] * dx[:, None, :]).flatten(1)

    obj = coverage(half)
    # Leave at least one context cell on each side for narrow pedestrians.
    radius = half + ((expand - 1) * half).clamp_min(1) if expand > 1 else half
    ring = coverage(radius).masked_fill((obj > 0).any(0), 0)
    weights = torch.cat((obj, ring), dim=0)
    mass = weights.sum(1, keepdim=True)
    return weights / mass.clamp_min(1e-8), mass.flatten() > 0


def smallness(wh: torch.Tensor) -> torch.Tensor:
    """Soft scale weight using normalized width and height, independent of grid stride."""
    side = wh.prod(-1).clamp_min(0).sqrt()
    return ((0.08 - side) / 0.045).clamp(0, 1)


def zoom_people(pair: torch.Tensor, labels: torch.Tensor):
    """Crop a CHW sensor pair around a small person. Labels are CPU [class,cx,cy,w,h]."""
    if not labels.numel() or random.random() >= 0.30:
        return pair, labels
    candidates = (smallness(labels[:, 3:5]) > 0).nonzero().flatten().tolist()
    if not candidates:
        return pair, labels
    focus = labels[random.choice(candidates)]
    height, width = pair.shape[-2:]
    ratio = random.uniform(0.62, 0.88)
    crop_w, crop_h = round(width * ratio), round(height * ratio)
    # Randomize the location of the chosen person to avoid a center prior.
    left = round(float(focus[1]) * width - random.uniform(0.2, 0.8) * crop_w)
    top = round(float(focus[2]) * height - random.uniform(0.2, 0.8) * crop_h)
    left, top = min(width - crop_w, max(0, left)), min(height - crop_h, max(0, top))
    size = labels.new_tensor([width, height])
    center = labels[:, 1:3] * size - labels.new_tensor([left, top])
    half = labels[:, 3:5] * size / 2
    limit = labels.new_tensor([crop_w, crop_h])
    lo = (center - half).clamp_min(0)
    hi = torch.minimum(center + half, limit)
    wh = (hi - lo).clamp_min(0)
    keep = (wh.prod(1) >= 0.4 * (2 * half).prod(1)) & (wh >= 1).all(1)
    if not keep.any():
        return pair, labels
    boxes = torch.cat((labels[:, :1], (lo + hi) / (2 * limit), wh / limit), dim=1)
    crop = pair[:, top:top + crop_h, left:left + crop_w]
    resized = F.interpolate(crop[None], (height, width), mode="bilinear", align_corners=False)
    return resized[0], boxes[keep]


def pseudo_domain(rgb: torch.Tensor, thermal: torch.Tensor):
    """Mix clean, RGB-only, thermal-only and joint shifts per BCHW sample."""
    batch = rgb.shape[0]

    def sample(low, high, channels=1):
        return rgb.new_empty((batch, channels, 1, 1)).uniform_(low, high)

    policy = torch.randint(4, (batch, 1, 1, 1), device=rgb.device)
    # Color temperature, exposure and tone response vary independently of IR gain.
    visible = rgb * sample(0.88, 1.12, 3) * sample(0.72, 1.3)
    visible = visible.clamp(0, 1).pow(sample(0.72, 1.38))
    visible = visible + torch.randn_like(rgb) * sample(0, 0.018)
    mean = thermal.mean((2, 3), keepdim=True)
    ir = (thermal - mean) * sample(0.7, 1.4) + mean + sample(-0.08, 0.08)
    ir = ir.clamp(0, 1).pow(sample(0.8, 1.25))
    # Simulate detector-column bias and shared grayscale noise, not false colors.
    bias = torch.randn_like(thermal[:, :1, :1, :]) * sample(0, 0.012)
    ir = ir + bias + torch.randn_like(thermal[:, :1]) * sample(0, 0.025)
    return (torch.where((policy == 1) | (policy == 3), visible.clamp(0, 1), rgb),
            torch.where(policy >= 2, ir.clamp(0, 1), thermal))
