import random
from typing import Dict, Tuple

import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    def __init__(self, c1: int, c2: int, stride: int = 1) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(c1, c2, 3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(c2),
            nn.SiLU(inplace=True),
            nn.Conv2d(c2, c2, 3, padding=1, bias=False),
            nn.BatchNorm2d(c2),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


def mixstyle(x: torch.Tensor, p: float = 0.5, alpha: float = 0.1) -> torch.Tensor:
    if random.random() > p or x.size(0) < 2:
        return x
    mu = x.mean(dim=[2, 3], keepdim=True)
    sig = x.std(dim=[2, 3], keepdim=True) + 1e-6
    x_normed = (x - mu) / sig
    perm = torch.randperm(x.size(0), device=x.device)
    lmda = torch.distributions.Beta(alpha, alpha).sample((x.size(0), 1, 1, 1)).to(x.device)
    return x_normed * (sig * lmda + sig[perm] * (1 - lmda)) + (mu * lmda + mu[perm] * (1 - lmda))


class TinyRGBTDetector(nn.Module):
    """A compact RGB-T detector used to validate the OBR-DG pipeline quickly."""

    def __init__(self, use_mixstyle: bool = False, modality_dropout: float = 0.0) -> None:
        super().__init__()
        self.use_mixstyle = use_mixstyle
        self.modality_dropout = modality_dropout
        self.rgb1 = ConvBlock(3, 32, 2)
        self.rgb2 = ConvBlock(32, 64, 2)
        self.rgb3 = ConvBlock(64, 128, 2)
        self.tir1 = ConvBlock(3, 32, 2)
        self.tir2 = ConvBlock(32, 64, 2)
        self.tir3 = ConvBlock(64, 128, 2)
        self.fuse = nn.Sequential(
            nn.Conv2d(256, 192, 1, bias=False),
            nn.BatchNorm2d(192),
            nn.SiLU(inplace=True),
            ConvBlock(192, 192, 1),
        )
        self.head = nn.Conv2d(192, 6, 1)

    def forward(self, rgb: torch.Tensor, tir: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        if self.training and self.modality_dropout > 0:
            if random.random() < self.modality_dropout:
                rgb = torch.zeros_like(rgb)
            if random.random() < self.modality_dropout:
                tir = torch.zeros_like(tir)
        r1, t1 = self.rgb1(rgb), self.tir1(tir)
        r2, t2 = self.rgb2(r1), self.tir2(t1)
        r3, t3 = self.rgb3(r2), self.tir3(t2)
        if self.training and self.use_mixstyle:
            r3, t3 = mixstyle(r3), mixstyle(t3)
        fused = self.fuse(torch.cat([r3, t3], dim=1))
        pred = self.head(fused)
        return pred, {"rgb": r3, "tir": t3, "fused": fused}


SUPPORTED_DETECTORS = ("icafusion", "yolo11", "tiny_rgbt")


def make_model(method: str, mode: str = "rgbt", detector: str = "icafusion", *, state_dict=None) -> nn.Module:
    del mode
    kwargs = {
        "use_mixstyle": method == "mixstyle",
        "modality_dropout": 0.25 if method == "modality_dropout" else 0.0,
    }
    normalized = detector.strip().lower().replace("-", "_")
    if normalized == "icafusion":
        from obr_dg.models.icafusion_detector import ICAFusionRGBTDetector

        use_p2 = method == "obr_dg" if state_dict is None else "lateral.0.weight" in state_dict
        return ICAFusionRGBTDetector(use_p2=use_p2, **kwargs)
    if normalized == "yolo11":
        from obr_dg.models.yolo11_rgbt_detector import YOLO11RGBTDetector

        return YOLO11RGBTDetector(**kwargs)
    if normalized == "tiny_rgbt":
        return TinyRGBTDetector(**kwargs)
    raise ValueError(f"Unsupported detector '{detector}'. Choose from {SUPPORTED_DETECTORS}.")
