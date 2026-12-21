import random
from typing import Dict, Tuple

import torch

from .pedestrian import pseudo_domain


def jitter_tensor(x: torch.Tensor, brightness: float, contrast: float, gamma: float, noise: float) -> torch.Tensor:
    mean = x.mean(dim=(1, 2), keepdim=True)
    x = (x - mean) * contrast + mean
    x = (x * brightness).clamp(0, 1).pow(gamma)
    if noise > 0:
        x = x + torch.randn_like(x) * noise
    return x.clamp(0, 1)


def _sample_rgb() -> Dict[str, float]:
    return {
        "brightness": random.uniform(0.65, 1.35),
        "contrast": random.uniform(0.75, 1.35),
        "gamma": random.uniform(0.75, 1.35),
        "noise": random.uniform(0.0, 0.035),
    }


def _sample_thermal() -> Dict[str, float]:
    return {
        "brightness": random.uniform(0.80, 1.20),
        "contrast": random.uniform(0.65, 1.45),
        "gamma": random.uniform(0.65, 1.45),
        "noise": random.uniform(0.0, 0.05),
    }


def _sample_shared() -> Dict[str, float]:
    return {
        "brightness": random.uniform(0.80, 1.20),
        "contrast": random.uniform(0.75, 1.35),
        "gamma": random.uniform(0.75, 1.35),
        "noise": random.uniform(0.0, 0.035),
    }


def apply_mcpda(rgb: torch.Tensor, tir: torch.Tensor, policy: str = "independent") -> Tuple[torch.Tensor, torch.Tensor]:
    """Apply one explicit MCPDA policy while preserving shared geometry."""
    if policy == "mixed":
        visible, infrared = pseudo_domain(rgb[None], tir[None])
        return visible[0], infrared[0]
    if policy == "clean":
        return rgb, tir
    if policy == "rgb_only":
        rgb = jitter_tensor(rgb, **_sample_rgb())
    elif policy == "thermal_only":
        tir = jitter_tensor(tir[:1], **_sample_thermal()).repeat(3, 1, 1)
    elif policy == "shared":
        params = _sample_shared()
        rgb = jitter_tensor(rgb, **params)
        tir = jitter_tensor(tir, **params)
    elif policy == "independent":
        rgb = jitter_tensor(rgb, **_sample_rgb())
        tir = jitter_tensor(tir[:1], **_sample_thermal()).repeat(3, 1, 1)
    else:
        raise ValueError(f"Unknown MCPDA policy: {policy}")
    if policy in {"thermal_only", "independent"}:
        if random.random() < 0.15:
            col = random.randrange(tir.shape[-1])
            tir[:, :, col : col + 1] = (tir[:, :, col : col + 1] * random.uniform(0.3, 1.7)).clamp(0, 1)
    return rgb, tir
