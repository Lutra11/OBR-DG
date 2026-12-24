"""Modality-Conditioned Pseudo-Domain Augmentation (MCPDA).

RGB and thermal appearance shifts are sampled independently while the paired
geometry and detection labels remain unchanged.  This creates source-only
pseudo domains without reading target-domain images or statistics.
"""

import random
from typing import Optional, Tuple

import torch

from .pedestrian import pseudo_domain, zoom_people


def paired_zoom(images: torch.Tensor, targets: torch.Tensor, probability: float = 0.30):
    """Apply the same viewport to both sensors before constructing either view."""
    if probability <= 0 or not targets.numel():
        return images, targets
    pairs, annotations = [], []
    for index, pair in enumerate(images):
        labels = targets[targets[:, 0] == index, 1:]
        pair, labels = zoom_people(pair, labels, probability)
        pairs.append(pair)
        annotations.append(torch.cat((labels.new_full((len(labels), 1), index), labels), dim=1))
    return torch.stack(pairs), torch.cat(annotations)


def _jitter(
    tensor: torch.Tensor,
    brightness: Tuple[float, float],
    contrast: Tuple[float, float],
    gamma: Tuple[float, float],
    noise: float,
) -> torch.Tensor:
    """Apply independently sampled per-image photometric shifts."""
    batch_shape = (tensor.shape[0], 1, 1, 1)
    brightness_value = torch.empty(batch_shape, device=tensor.device).uniform_(*brightness)
    contrast_value = torch.empty(batch_shape, device=tensor.device).uniform_(*contrast)
    gamma_value = torch.empty(batch_shape, device=tensor.device).uniform_(*gamma)
    mean = tensor.mean(dim=(2, 3), keepdim=True)
    shifted = ((tensor - mean) * contrast_value + mean).mul(brightness_value).clamp(0, 1).pow(gamma_value)
    if noise > 0:
        noise_scale = torch.empty(batch_shape, device=tensor.device).uniform_(0, noise)
        shifted = shifted + torch.randn_like(shifted) * noise_scale
    return shifted.clamp(0, 1)


def mcpda(rgb: torch.Tensor, infrared: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Generate one modality-specific pseudo-domain view of an RGB-T batch."""
    rgb_augmented = _jitter(rgb, (0.65, 1.35), (0.75, 1.35), (0.75, 1.35), 0.035)
    infrared_augmented = _jitter(infrared, (0.80, 1.20), (0.65, 1.45), (0.65, 1.45), 0.05)
    if random.random() < 0.15:
        column = random.randrange(infrared_augmented.shape[-1])
        infrared_augmented[..., column : column + 1] *= random.uniform(0.3, 1.7)
        infrared_augmented.clamp_(0, 1)
    return rgb_augmented, infrared_augmented


def augment_inputs(
    method: str,
    rgb: torch.Tensor,
    infrared: torch.Tensor,
    mcpda_methods,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
    """Route formal methods to MCPDA or to the two-view AugMix baseline."""
    if method == "obr_dg":
        visible, thermal = pseudo_domain(rgb, infrared)
        return visible, thermal, None
    if method in mcpda_methods:
        augmented_rgb, augmented_ir = mcpda(rgb, infrared)
        return augmented_rgb, augmented_ir, None
    if method == "augmix":
        first = mcpda(rgb, infrared)
        second = mcpda(rgb, infrared)
        return first[0], first[1], second
    return rgb, infrared, None
