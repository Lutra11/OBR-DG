"""Integrated AugMix and MixStyle comparison helpers (not OBR-DG innovations)."""

import random
from typing import Iterable, List

import torch
import torch.nn.functional as F


def _mixstyle(tensor: torch.Tensor, probability: float = 0.5, alpha: float = 0.1) -> torch.Tensor:
    if not tensor.requires_grad or tensor.shape[0] < 2 or random.random() > probability:
        return tensor
    mean = tensor.mean(dim=(2, 3), keepdim=True)
    std = tensor.var(dim=(2, 3), keepdim=True, unbiased=False).add(1e-6).sqrt()
    permutation = torch.randperm(tensor.shape[0], device=tensor.device)
    weight = torch.distributions.Beta(alpha, alpha).sample((tensor.shape[0], 1, 1, 1)).to(tensor.device)
    mixed_mean = mean * weight + mean[permutation] * (1 - weight)
    mixed_std = std * weight + std[permutation] * (1 - weight)
    return (tensor - mean) / std * mixed_std + mixed_mean


class MixStyleHook:
    def __init__(self, model: torch.nn.Module, layer_index: int = 20) -> None:
        base = model.module if hasattr(model, "module") else model
        self.handle = base.model[layer_index].register_forward_hook(self._hook)

    @staticmethod
    def _hook(module, inputs, output):
        del inputs
        return _mixstyle(output) if module.training else output

    def close(self) -> None:
        self.handle.remove()


def prediction_jsd(predictions: Iterable[List[torch.Tensor]]) -> torch.Tensor:
    probability_sets = [torch.cat([level[..., 4:].sigmoid().reshape(-1) for level in prediction]) for prediction in predictions]
    mean_probability = torch.stack(probability_sets).mean(dim=0).clamp(1e-6, 1 - 1e-6)
    losses = []
    for probability in probability_sets:
        probability = probability.clamp(1e-6, 1 - 1e-6)
        losses.append(
            probability * (probability / mean_probability).log()
            + (1 - probability) * ((1 - probability) / (1 - mean_probability)).log()
        )
    return torch.stack([loss.mean() for loss in losses]).mean()
