from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from obr_dg.models.tiny_rgbt_detector import mixstyle


class ConvBNAct(nn.Module):
    def __init__(self, c1: int, c2: int, stride: int = 1) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(c1, c2, 3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(c2),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class ResidualBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.body = nn.Sequential(ConvBNAct(channels, channels), ConvBNAct(channels, channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.body(x)


class IterativeCrossAttention(nn.Module):
    """Efficient RGB-T cross-attention used by the project ICAFusion adapter."""

    def __init__(self, channels: int, iterations: int = 2) -> None:
        super().__init__()
        hidden = max(channels // 4, 16)
        self.iterations = iterations
        self.rgb_channel = nn.Sequential(
            nn.Conv2d(channels, hidden, 1), nn.SiLU(inplace=True), nn.Conv2d(hidden, channels, 1), nn.Sigmoid()
        )
        self.tir_channel = nn.Sequential(
            nn.Conv2d(channels, hidden, 1), nn.SiLU(inplace=True), nn.Conv2d(hidden, channels, 1), nn.Sigmoid()
        )
        self.rgb_spatial = nn.Sequential(nn.Conv2d(2, 1, 7, padding=3), nn.Sigmoid())
        self.tir_spatial = nn.Sequential(nn.Conv2d(2, 1, 7, padding=3), nn.Sigmoid())
        self.rgb_update = nn.Conv2d(channels, channels, 1, bias=False)
        self.tir_update = nn.Conv2d(channels, channels, 1, bias=False)

    @staticmethod
    def _spatial_descriptor(x: torch.Tensor) -> torch.Tensor:
        return torch.cat((x.mean(dim=1, keepdim=True), x.amax(dim=1, keepdim=True)), dim=1)

    def forward(self, rgb: torch.Tensor, tir: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        for _ in range(self.iterations):
            rgb_gate = self.rgb_channel(tir.mean(dim=(2, 3), keepdim=True))
            tir_gate = self.tir_channel(rgb.mean(dim=(2, 3), keepdim=True))
            rgb_spatial = self.rgb_spatial(self._spatial_descriptor(tir))
            tir_spatial = self.tir_spatial(self._spatial_descriptor(rgb))
            next_rgb = rgb + self.rgb_update(tir * rgb_gate * rgb_spatial)
            next_tir = tir + self.tir_update(rgb * tir_gate * tir_spatial)
            rgb, tir = next_rgb, next_tir
        return rgb, tir


class ICAFusionRGBTDetector(nn.Module):
    """Project-native ICAFusion-compatible RGB-T detector.

    The forward contract is shared by all OBR-DG experiments: a six-channel
    detection grid plus RGB, thermal and fused feature maps.
    """

    def __init__(self, use_mixstyle: bool = False, modality_dropout: float = 0.0,
                 use_p2: bool = False) -> None:
        super().__init__()
        self.use_mixstyle = use_mixstyle
        self.modality_dropout = modality_dropout
        self.rgb_stem = ConvBNAct(3, 32, 2)
        self.tir_stem = ConvBNAct(3, 32, 2)
        self.rgb_stage2 = nn.Sequential(ConvBNAct(32, 64, 2), ResidualBlock(64))
        self.tir_stage2 = nn.Sequential(ConvBNAct(32, 64, 2), ResidualBlock(64))
        self.cross2 = IterativeCrossAttention(64)
        self.rgb_stage3 = nn.Sequential(ConvBNAct(64, 128, 2), ResidualBlock(128))
        self.tir_stage3 = nn.Sequential(ConvBNAct(64, 128, 2), ResidualBlock(128))
        self.cross3 = IterativeCrossAttention(128)
        self.fuse = nn.Sequential(
            nn.Conv2d(512, 192, 1, bias=False),
            nn.BatchNorm2d(192),
            nn.SiLU(inplace=True),
            ResidualBlock(192),
        )
        self.use_p2 = use_p2
        if use_p2:
            # Keep the stride-8 receptive field and inject aligned stride-4 detail.
            self.context = nn.Sequential(
                nn.Conv2d(192, 64, 1, bias=False), nn.BatchNorm2d(64), nn.SiLU(),
                nn.Conv2d(64, 64, 3, padding=2, dilation=2, bias=False), nn.BatchNorm2d(64),
            )
            self.lateral = nn.Sequential(nn.Conv2d(128, 64, 1, bias=False), nn.BatchNorm2d(64))
            self.refine = nn.Sequential(nn.SiLU(), ResidualBlock(64))
        self.head = nn.Conv2d(64 if use_p2 else 192, 6, 1)

    def _regularize_inputs(self, rgb: torch.Tensor, tir: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.training and self.modality_dropout > 0:
            if torch.rand((), device=rgb.device).item() < self.modality_dropout:
                rgb = torch.zeros_like(rgb)
            if torch.rand((), device=tir.device).item() < self.modality_dropout:
                tir = torch.zeros_like(tir)
        return rgb, tir

    def forward(self, rgb: torch.Tensor, tir: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        rgb, tir = self._regularize_inputs(rgb, tir)
        rgb = self.rgb_stage2(self.rgb_stem(rgb))
        tir = self.tir_stage2(self.tir_stem(tir))
        r2, t2 = self.cross2(rgb, tir)
        rgb = self.rgb_stage3(r2)
        tir = self.tir_stage3(t2)
        rgb, tir = self.cross3(rgb, tir)
        if self.training and self.use_mixstyle:
            rgb, tir = mixstyle(rgb), mixstyle(tir)
        fused = self.fuse(torch.cat((rgb, tir, rgb - tir, rgb * tir), dim=1))
        if self.use_p2:
            context = F.interpolate(self.context(fused), size=r2.shape[-2:], mode="nearest")
            fused = self.refine(self.lateral(torch.cat((r2, t2), dim=1)) + context)
            rgb, tir = r2, t2
        return self.head(fused), {"rgb": rgb, "tir": tir, "fused": fused}
