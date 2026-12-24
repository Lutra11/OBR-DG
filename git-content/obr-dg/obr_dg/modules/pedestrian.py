"""Source-only multi-scale supervision and paired view generation."""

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


def largeness(wh: torch.Tensor) -> torch.Tensor:
    """Gradually route larger boxes to P4 without a hard size boundary."""
    side = wh.prod(-1).clamp_min(0).sqrt()
    return ((side - 0.08) / 0.08).clamp(0, 1)


def zoom_people(pair: torch.Tensor, labels: torch.Tensor, probability: float = 0.30):
    """Crop a CHW sensor pair around a small person. Labels are CPU [class,cx,cy,w,h]."""
    if not labels.numel() or random.random() >= probability:
        return pair, labels
    small = smallness(labels[:, 3:5])
    candidates = (small > 0).nonzero().flatten().tolist()
    if not candidates:
        return pair, labels
    focus_idx = random.choice(candidates)
    focus = labels[focus_idx]
    height, width = pair.shape[-2:]
    mixed = (small == 0).any().item()
    ratio = random.uniform(0.80, 0.95) if mixed else random.uniform(0.65, 0.88)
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
    # Compare with the originally visible extent, including frames with truncated GT.
    original = labels[:, 1:3] * size
    visible = torch.minimum(original + half, size) - (original - half).clamp_min(0)
    retained = wh.prod(1) / visible.clamp_min(0).prod(1).clamp_min(1e-6)
    keep = (retained >= 0.4) & (wh >= 1).all(1)
    # Never trade a medium/large person for a close-up or leave a substantial
    # unlabeled fragment as a negative example.
    if (not keep[focus_idx] or ((small == 0) & (retained < 0.85)).any()
            or ((~keep) & (retained > 0.15)).any()):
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
    # Avoid teaching the model to infer the pseudo-domain from letterbox margins.
    padding = ((rgb == 114 / 255).all(1, keepdim=True)
               & (thermal == 114 / 255).all(1, keepdim=True))
    pixels = (~padding).to(rgb.dtype)
    count = pixels.sum((2, 3), keepdim=True).clamp_min(1)
    # Supplement jitter with a smooth exposure correction derived only from the
    # current source image. Preserve color ratios while lifting dark midtones.
    luma = 0.299 * rgb[:, :1] + 0.587 * rgb[:, 1:2] + 0.114 * rgb[:, 2:3]
    brightness = ((luma * pixels).sum((2, 3), keepdim=True) / count).clamp(0.04, 0.95)
    gamma = (sample(0.28, 0.55).log() / brightness.log()).clamp(0.55, 1.45)
    corrected = rgb * luma.clamp_min(0.02).pow(gamma - 1)
    visible = rgb * sample(0.88, 1.12, 3) * sample(0.72, 1.3)
    visible = visible.clamp(0, 1).pow(sample(0.72, 1.38))
    visible = torch.where(sample(0, 1) < 0.5, corrected, visible)
    visible = torch.lerp(visible, visible.mean(1, keepdim=True), sample(0, 0.35))
    visible = visible + torch.randn_like(rgb) * sample(0, 0.018)
    mean = (thermal * pixels).sum((2, 3), keepdim=True) / count
    ir = (thermal - mean) * sample(0.7, 1.4) + mean + sample(-0.08, 0.08)
    ir = ir.clamp(0, 1).pow(sample(0.8, 1.25))
    # Simulate detector-column bias and shared grayscale noise, not false colors.
    bias = torch.randn_like(thermal[:, :1, :1, :]) * sample(0, 0.012)
    ir = ir + bias + torch.randn_like(thermal[:, :1]) * sample(0, 0.025)
    return (torch.where(((policy == 1) | (policy == 3)) & ~padding, visible.clamp(0, 1), rgb),
            torch.where((policy >= 2) & ~padding, ir.clamp(0, 1), thermal))
