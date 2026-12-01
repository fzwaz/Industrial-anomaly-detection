"""Image and ground-truth mask preprocessing utilities."""

from typing import Tuple

import numpy as np
import torch
from PIL import Image
from torchvision import transforms
from torchvision.transforms import InterpolationMode

from src.config import IMAGENET_MEAN, IMAGENET_STD


def get_image_transform(image_size: int = 224) -> transforms.Compose:
    """Return standard ImageNet preprocessing pipeline for RGB images."""
    return transforms.Compose(
        [
            transforms.Resize(
                (image_size, image_size),
                interpolation=InterpolationMode.BILINEAR,
            ),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def get_mask_transform(image_size: int = 224) -> transforms.Compose:
    """Return nearest-neighbor mask preprocessing pipeline."""
    return transforms.Compose(
        [
            transforms.Resize(
                (image_size, image_size),
                interpolation=InterpolationMode.NEAREST,
            ),
            transforms.PILToTensor(),
        ]
    )


def preprocess_pil_image(
    image: Image.Image, image_size: int = 224
) -> Tuple[torch.Tensor, np.ndarray]:
    """Convert a PIL image to RGB, return normalized tensor (1, C, H, W) and resized RGB array."""
    rgb_image = image.convert("RGB")
    resized_rgb = np.array(
        rgb_image.resize((image_size, image_size), resample=Image.BILINEAR)
    )
    tensor = get_image_transform(image_size)(rgb_image).unsqueeze(0)
    return tensor, resized_rgb


def denormalize_image(tensor: torch.Tensor) -> np.ndarray:
    """Convert a normalized (C, H, W) image tensor back to uint8 RGB (H, W, 3)."""
    img = tensor.detach().cpu().clone()
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    img = (img * std + mean).clamp(0.0, 1.0)
    return (img.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
