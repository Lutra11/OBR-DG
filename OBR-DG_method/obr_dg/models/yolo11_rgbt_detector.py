from typing import Dict, Tuple

import torch
import torch.nn as nn

from obr_dg.models.tiny_rgbt_detector import mixstyle


class Conv(nn.Module):
    def __init__(self, c1: int, c2: int, k: int = 3, s: int = 1, p: int | None = None) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(c1, c2, k, stride=s, padding=k // 2 if p is None else p, bias=False),
            nn.BatchNorm2d(c2),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class Bottleneck(nn.Module):
    def __init__(self, channels: int, shortcut: bool = True) -> None:
        super().__init__()
        hidden = max(channels // 2, 16)
        self.cv1 = Conv(channels, hidden, 3)
        self.cv2 = Conv(hidden, channels, 3)
        self.shortcut = shortcut

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.cv2(self.cv1(x))
        return x + y if self.shortcut else y


class C3k2(nn.Module):
    """Compact C3k2-style block used by YOLO11 backbones."""

    def __init__(self, c1: int, c2: int, repeats: int = 1) -> None:
        super().__init__()
        hidden = max(c2 // 2, 16)
        self.cv1 = Conv(c1, hidden, 1)
        self.cv2 = Conv(c1, hidden, 1)
        self.blocks = nn.Sequential(*[Bottleneck(hidden) for _ in range(repeats)])
        self.cv3 = Conv(hidden * 2, c2, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.cv3(torch.cat((self.blocks(self.cv1(x)), self.cv2(x)), dim=1))


class SPPF(nn.Module):
    def __init__(self, c1: int, c2: int, kernel: int = 5) -> None:
        super().__init__()
        hidden = max(c1 // 2, 16)
        self.cv1 = Conv(c1, hidden, 1)
        self.cv2 = Conv(hidden * 4, c2, 1)
        self.pool = nn.MaxPool2d(kernel, stride=1, padding=kernel // 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.cv1(x)
        y1 = self.pool(x)
        y2 = self.pool(y1)
        y3 = self.pool(y2)
        return self.cv2(torch.cat((x, y1, y2, y3), dim=1))


class C2PSA(nn.Module):
    """Small spatial-attention block inspired by YOLO11 C2PSA."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        hidden = max(channels // 2, 16)
        self.reduce = Conv(channels, hidden, 1)
        self.attn = nn.Sequential(
            nn.Conv2d(hidden, hidden, 1, bias=False),
            nn.BatchNorm2d(hidden),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, hidden, 7, padding=3, groups=hidden, bias=False),
            nn.BatchNorm2d(hidden),
            nn.Sigmoid(),
        )
        self.expand = Conv(hidden, channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.reduce(x)
        return x + self.expand(y * self.attn(y))


class YOLO11Stream(nn.Module):
    def __init__(self, width: int = 48) -> None:
        super().__init__()
        self.stem = Conv(3, width, 3, 2)
        self.stage2 = nn.Sequential(Conv(width, width * 2, 3, 2), C3k2(width * 2, width * 2, 1))
        self.stage3 = nn.Sequential(Conv(width * 2, width * 4, 3, 2), C3k2(width * 4, width * 4, 2))
        self.sppf = SPPF(width * 4, width * 4)
        self.psa = C2PSA(width * 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stage2(x)
        x = self.stage3(x)
        return self.psa(self.sppf(x))


class YOLO11RGBTDetector(nn.Module):
    """YOLO11-style dual-stream RGB-T detector with the project's 6-channel grid head."""

    def __init__(self, use_mixstyle: bool = False, modality_dropout: float = 0.0, width: int = 48) -> None:
        super().__init__()
        self.use_mixstyle = use_mixstyle
        self.modality_dropout = modality_dropout
        self.rgb = YOLO11Stream(width)
        self.tir = YOLO11Stream(width)
        channels = width * 4
        self.fuse = nn.Sequential(
            Conv(channels * 4, channels * 2, 1),
            C3k2(channels * 2, channels * 2, 2),
            C2PSA(channels * 2),
        )
        self.head = nn.Sequential(
            Conv(channels * 2, channels, 3),
            nn.Conv2d(channels, 6, 1),
        )

    def _regularize_inputs(self, rgb: torch.Tensor, tir: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.training and self.modality_dropout > 0:
            if torch.rand((), device=rgb.device).item() < self.modality_dropout:
                rgb = torch.zeros_like(rgb)
            if torch.rand((), device=tir.device).item() < self.modality_dropout:
                tir = torch.zeros_like(tir)
        return rgb, tir

    def forward(self, rgb: torch.Tensor, tir: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        rgb, tir = self._regularize_inputs(rgb, tir)
        r3 = self.rgb(rgb)
        t3 = self.tir(tir)
        if self.training and self.use_mixstyle:
            r3, t3 = mixstyle(r3), mixstyle(t3)
        fused = self.fuse(torch.cat((r3, t3, r3 - t3, r3 * t3), dim=1))
        pred = self.head(fused)
        return pred, {"rgb": r3, "tir": t3, "fused": fused}
