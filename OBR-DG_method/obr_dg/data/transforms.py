import random
from typing import Tuple

import numpy as np
from PIL import Image
import torch


def pil_to_tensor(img: Image.Image, size: int, rgb: bool) -> torch.Tensor:
    mode = "RGB" if rgb else "L"
    img = img.convert(mode).resize((size, size), Image.BILINEAR)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    if rgb:
        arr = np.transpose(arr, (2, 0, 1))
    else:
        arr = np.repeat(arr[None, :, :], 3, axis=0)
    return torch.from_numpy(arr)


def horizontal_flip(rgb: Image.Image, tir: Image.Image, labels: torch.Tensor) -> Tuple[Image.Image, Image.Image, torch.Tensor]:
    rgb = rgb.transpose(Image.FLIP_LEFT_RIGHT)
    tir = tir.transpose(Image.FLIP_LEFT_RIGHT)
    labels = labels.clone()
    if labels.numel() > 0:
        labels[:, 1] = 1.0 - labels[:, 1]
    return rgb, tir, labels


def maybe_shared_geometry(rgb: Image.Image, tir: Image.Image, labels: torch.Tensor, p_flip: float = 0.5):
    if random.random() < p_flip:
        return horizontal_flip(rgb, tir, labels)
    return rgb, tir, labels
