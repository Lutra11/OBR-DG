"""EMA teacher branch used by OBR-DG relational consistency.

The official ICAFusion ModelEMA implementation owns parameter and floating
buffer updates.  This module owns the OBR-DG-specific feature observation,
clean-view teacher forward pass, and consistency-weight schedule.
"""

from typing import Dict, Iterable

import torch


class FeatureCapture:
    """Capture RGB, thermal and fused P3 features without changing the detector."""

    def __init__(self, model: torch.nn.Module, indices: Iterable[int] = (4, 14, 20)) -> None:
        base = model.module if hasattr(model, "module") else model
        self.features: Dict[int, torch.Tensor] = {}
        self.handles = [base.model[index].register_forward_hook(self._make_hook(index)) for index in indices]

    def _make_hook(self, index: int):
        def hook(module, inputs, output):
            del module, inputs
            self.features[index] = output

        return hook

    def clear(self) -> None:
        self.features.clear()

    def close(self) -> None:
        for handle in self.handles:
            handle.remove()


def ema_teacher_forward(
    teacher: torch.nn.Module,
    capture: FeatureCapture,
    clean_rgb: torch.Tensor,
    clean_infrared: torch.Tensor,
) -> None:
    """Extract stable teacher relations from the unperturbed source view."""
    capture.clear()
    with torch.no_grad():
        teacher(clean_rgb, clean_infrared)


def consistency_ramp(epoch: int, warmup_epochs: int, ramp_epochs: int) -> float:
    """Delay and smoothly introduce the teacher-student relation objective."""
    if epoch < warmup_epochs:
        return 0.0
    return min(1.0, (epoch - warmup_epochs + 1) / max(1, ramp_epochs))
