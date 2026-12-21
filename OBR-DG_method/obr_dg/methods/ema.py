import torch
import torch.nn as nn


@torch.no_grad()
def update_ema(teacher: nn.Module, student: nn.Module, decay: float) -> None:
    for teacher_param, student_param in zip(teacher.parameters(), student.parameters()):
        teacher_param.lerp_(student_param, 1 - decay)
    # Evaluation-mode BatchNorm needs running statistics as well as affine weights.
    for target, source in zip(teacher.buffers(), student.buffers()):
        if target.is_floating_point():
            target.lerp_(source, 1 - decay)
        else:
            target.copy_(source)
