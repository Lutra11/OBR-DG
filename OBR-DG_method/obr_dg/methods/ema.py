import torch.nn as nn


def update_ema(teacher: nn.Module, student: nn.Module, decay: float) -> None:
    for teacher_param, student_param in zip(teacher.parameters(), student.parameters()):
        teacher_param.data.mul_(decay).add_(student_param.data, alpha=1 - decay)
