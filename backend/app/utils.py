from __future__ import annotations

import io
from typing import Tuple

import numpy as np
from PIL import Image
import cv2
import torch
from torchvision import transforms


def read_image_from_bytes(image_bytes: bytes) -> Image.Image:
    """Convert uploaded bytes into a normalized RGB PIL image."""
    image = Image.open(io.BytesIO(image_bytes))
    if image.mode != "RGB":
        image = image.convert("RGB")
    return image


def preprocess_image(image: Image.Image) -> torch.Tensor:
    """Resize and normalize the PIL image for the model."""
    transform = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    return transform(image).unsqueeze(0)


def overlay_heatmap_on_image(image: Image.Image, heatmap: np.ndarray) -> Image.Image:
    """Overlay a heatmap onto the original image for visualization."""
    base = image.resize((224, 224))
    heatmap_uint8 = np.uint8(255 * heatmap)
    colored = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    colored = cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)
    overlay = Image.fromarray(colored).resize(base.size)
    blended = Image.blend(base, overlay, alpha=0.45)
    return blended
