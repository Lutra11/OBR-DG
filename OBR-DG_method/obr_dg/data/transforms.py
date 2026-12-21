import random
from typing import Tuple

import numpy as np
from PIL import Image
import torch


def pil_to_tensor(img: Image.Image, size: int, rgb: bool) -> torch.Tensor:
    mode = "RGB" if rgb else "L"
    img = img.convert(mode).resize((size, size), Image.Resampling.BILINEAR)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    if rgb:
        arr = np.transpose(arr, (2, 0, 1))
    else:
        arr = np.repeat(arr[None, :, :], 3, axis=0)
    return torch.from_numpy(arr)


def horizontal_flip(rgb: Image.Image, tir: Image.Image, labels: torch.Tensor) -> Tuple[Image.Image, Image.Image, torch.Tensor]:
    rgb = rgb.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    tir = tir.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    labels = labels.clone()
    if labels.numel() > 0:
        labels[:, 1] = 1.0 - labels[:, 1]
    return rgb, tir, labels


def maybe_shared_geometry(rgb: Image.Image, tir: Image.Image, labels: torch.Tensor,
                          p_flip: float = 0.5, scale_jitter: bool = False):
    if random.random() < p_flip:
        rgb, tir, labels = horizontal_flip(rgb, tir, labels)
    if not scale_jitter or random.random() >= 0.5:
        return rgb, tir, labels

    # Use the same normalized viewport even if sensor resolutions differ.
    scale = random.uniform(0.80, 1.20)
    left, top = (random.random() * (1 - scale) for _ in range(2))
    if labels.numel():
        center = labels[:, 1:3] * scale + labels.new_tensor([left, top])
        half = labels[:, 3:5] * (scale / 2)
        lo, hi = (center - half).clamp(0, 1), (center + half).clamp(0, 1)
        extent = hi - lo
        visible = extent.prod(1) / (2 * half).prod(1).clamp_min(1e-9)
        keep = visible >= 0.4
        if not keep.any():
            return rgb, tir, labels
        labels = torch.cat((labels[:, :1], (lo + hi) / 2, extent), dim=1)[keep]

    def transform(image: Image.Image) -> Image.Image:
        width, height = image.size
        viewport = (-left * width / scale, -top * height / scale,
                    (1 - left) * width / scale, (1 - top) * height / scale)
        return image.transform(image.size, Image.Transform.EXTENT, viewport, Image.Resampling.BILINEAR,
                               fillcolor=(114, 114, 114) if image.mode == "RGB" else 114)

    return transform(rgb.convert("RGB")), transform(tir.convert("L")), labels
