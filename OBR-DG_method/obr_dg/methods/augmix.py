import math
import random
from typing import Callable, Tuple

import torch
import torch.nn.functional as F


TensorOp = Callable[[torch.Tensor], torch.Tensor]


def _brightness(x: torch.Tensor) -> torch.Tensor:
    return (x * random.uniform(0.6, 1.4)).clamp(0, 1)


def _contrast(x: torch.Tensor) -> torch.Tensor:
    mean = x.mean(dim=(1, 2), keepdim=True)
    return ((x - mean) * random.uniform(0.6, 1.4) + mean).clamp(0, 1)


def _gamma(x: torch.Tensor) -> torch.Tensor:
    return x.clamp(1e-6, 1).pow(random.uniform(0.65, 1.45))


def _noise(x: torch.Tensor) -> torch.Tensor:
    return (x + torch.randn_like(x) * random.uniform(0.0, 0.06)).clamp(0, 1)


def _posterize(x: torch.Tensor) -> torch.Tensor:
    levels = random.choice((16, 32, 64))
    return (torch.round(x * (levels - 1)) / (levels - 1)).clamp(0, 1)


def _solarize(x: torch.Tensor) -> torch.Tensor:
    threshold = random.uniform(0.35, 0.75)
    return torch.where(x < threshold, x, 1.0 - x)


OPS: Tuple[TensorOp, ...] = (_brightness, _contrast, _gamma, _noise, _posterize, _solarize)


def _augment_chain(x: torch.Tensor, depth: int) -> torch.Tensor:
    out = x
    for _ in range(depth):
        out = random.choice(OPS)(out)
    return out


def augment_and_mix(x: torch.Tensor, width: int = 3, depth: int = -1, alpha: float = 1.0) -> torch.Tensor:
    """Tensor AugMix using appearance-only operators so detection boxes stay valid."""
    weights = torch.distributions.Dirichlet(torch.full((width,), alpha)).sample().to(x)
    mix_weight = float(torch.distributions.Beta(alpha, alpha).sample())
    mixed = torch.zeros_like(x)
    for index in range(width):
        chain_depth = random.randint(1, 3) if depth <= 0 else depth
        mixed = mixed + weights[index] * _augment_chain(x, chain_depth)
    return ((1.0 - mix_weight) * x + mix_weight * mixed).clamp(0, 1)


def apply_augmix_pair(rgb: torch.Tensor, tir: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    return augment_and_mix(rgb), augment_and_mix(tir)


def augmix_jsd_loss(pred_clean: torch.Tensor, pred_one: torch.Tensor, pred_two: torch.Tensor) -> torch.Tensor:
    """Bernoulli Jensen-Shannon consistency for dense detector outputs."""
    probabilities = [tensor.sigmoid().clamp(1e-6, 1 - 1e-6) for tensor in (pred_clean, pred_one, pred_two)]
    mixture = torch.stack(probabilities).mean(0).clamp(1e-6, 1 - 1e-6)

    def bernoulli_kl(probability: torch.Tensor) -> torch.Tensor:
        return (
            probability * (probability.log() - mixture.log())
            + (1 - probability) * ((1 - probability).log() - (1 - mixture).log())
        ).mean()

    loss = sum(bernoulli_kl(probability) for probability in probabilities) / len(probabilities)
    return loss if math.isfinite(float(loss.detach())) else F.mse_loss(probabilities[1], probabilities[0].detach())
