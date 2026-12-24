"""EMA teacher branch used by OBR-DG relational consistency.

The official ICAFusion ModelEMA implementation owns parameter and floating
buffer updates.  This module owns the OBR-DG-specific feature observation,
clean-view teacher forward pass, and consistency-weight schedule.
"""

from typing import Dict, Iterable

import torch


FULL_LAYERS = (2, 12, 4, 14, 20, 6, 16, 21)
FUSION_LAYERS = (20, 21, 22)


def enable_balanced_pooling(model: torch.nn.Module) -> None:
    """Use convex average/max mixtures in the three full-model fusion blocks."""
    for i in FUSION_LAYERS:
        fusion = model.model[i]
        fusion.vis_coefficient.normalized = True
        fusion.ir_coefficient.normalized = True


class FeatureCapture:
    """Capture the requested layers without changing the detector outputs."""

    def __init__(self, model: torch.nn.Module, indices: Iterable[int] = (4, 14, 20)) -> None:
        base = model.module if hasattr(model, "module") else model
        self.indices = tuple(indices)
        self.features: Dict[int, torch.Tensor] = {}
        self.handles = [base.model[index].register_forward_hook(self._make_hook(index)) for index in self.indices]

    def _make_hook(self, index: int):
        def hook(module, inputs, output):
            del module, inputs
            self.features[index] = output

        return hook

    def clear(self) -> None:
        self.features.clear()

    def close(self) -> None:
        self.clear()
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
    # The student uses nearest upsampling for deterministic CUDA backprop.
    # Align only the feature sampling operator, keeping BN and dropout in eval.
    blocks = [teacher.model[i] for i in FUSION_LAYERS] if 21 in capture.indices else []
    try:
        for block in blocks:
            block.relation_view = True
        with torch.no_grad():
            teacher(clean_rgb, clean_infrared)
    finally:
        for block in blocks:
            del block.relation_view


def consistency_ramp(epoch: int, warmup_epochs: int, ramp_epochs: int) -> float:
    """Delay and smoothly introduce the teacher-student relation objective."""
    if epoch < warmup_epochs:
        return 0.0
    return min(1.0, (epoch - warmup_epochs + 1) / max(1, ramp_epochs))
