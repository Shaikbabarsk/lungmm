"""Image transforms shared by training and inference."""

from __future__ import annotations

from typing import Callable

import numpy as np
import torch
from PIL import Image
from torchvision import transforms


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def load_rgb_image(path: str) -> Image.Image:
    """Load image as RGB PIL (replicates grayscale to 3 channels via convert)."""
    return Image.open(path).convert("RGB")


def build_image_transforms(image_size: int = 224, train: bool = False) -> Callable:
    """Return torchvision compose. Train adds light augmentations."""
    ops: list = [
        transforms.Resize((image_size, image_size)),
    ]
    if train:
        ops.extend(
            [
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(degrees=10),
                transforms.ColorJitter(brightness=0.1, contrast=0.1),
            ]
        )
    ops.extend(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    return transforms.Compose(ops)


def empty_image_tensor(image_size: int = 224) -> torch.Tensor:
    """Zero tensor used when a modality is missing."""
    return torch.zeros(3, image_size, image_size, dtype=torch.float32)


def denoise_light(arr: np.ndarray) -> np.ndarray:
    """Optional light median blur; no-op-friendly for RGB uint8 arrays."""
    try:
        import cv2

        return cv2.medianBlur(arr, 3)
    except Exception:
        return arr
