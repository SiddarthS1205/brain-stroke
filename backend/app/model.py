from __future__ import annotations

import base64
import io
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from . import gradcam
from .utils import overlay_heatmap_on_image, preprocess_image

MODEL_NAME = "HeuristicCNN-v0"
CLASS_NAMES = ["stroke", "no_stroke"]


class StrokeHeuristicCNN(nn.Module):
    """
    A lightweight CNN with deterministic weights.
    It is not trained on real data but provides a stable pipeline
    and supports Grad-CAM visualization.
    """

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 8, kernel_size=3, padding=1, bias=True)
        self.conv2 = nn.Conv2d(8, 16, kernel_size=3, padding=1, bias=True)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(16, 2)
        self._initialize_weights()
        self.target_layer = self.conv2

    def _initialize_weights(self) -> None:
        # Positive, smoothing filters to avoid random outputs.
        nn.init.constant_(self.conv1.weight, 1 / 9)
        nn.init.constant_(self.conv1.bias, 0.0)
        nn.init.constant_(self.conv2.weight, 1 / 9)
        nn.init.constant_(self.conv2.bias, 0.0)
        with torch.no_grad():
            # Bias pushes probability slightly toward "no_stroke" until real training.
            self.fc.weight = nn.Parameter(torch.tensor([[0.5] * 16, [-0.5] * 16]))
            self.fc.bias = nn.Parameter(torch.tensor([0.0, 0.5]))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = self.pool(x)
        x = torch.flatten(x, 1)
        logits = self.fc(x)
        return logits


def load_model(device: str = "cpu") -> nn.Module:
    model = StrokeHeuristicCNN().to(device)
    model.eval()
    return model


def predict_with_explanations(
    model: nn.Module, image: Image.Image, device: str = "cpu"
) -> Tuple[str, float, str]:
    """Run a forward pass and produce label, confidence, and heatmap (base64 PNG)."""
    tensor = preprocess_image(image).to(device)
    tensor.requires_grad_(True)

    outputs = model(tensor)
    probs = torch.softmax(outputs, dim=1)
    confidence, class_idx = torch.max(probs, dim=1)

    heatmap = gradcam.generate_gradcam(model, model.target_layer, tensor, class_idx.item())
    overlay = overlay_heatmap_on_image(image, heatmap)
    buffer = io.BytesIO()
    overlay.save(buffer, format="PNG")
    heatmap_b64 = base64.b64encode(buffer.getvalue()).decode("utf-8")

    label = CLASS_NAMES[class_idx.item()]
    return label, float(confidence.item()), heatmap_b64
