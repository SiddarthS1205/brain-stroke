from __future__ import annotations

from typing import Callable

import cv2
import numpy as np
import torch
from torch import nn


def generate_gradcam(
    model: nn.Module, target_layer: nn.Module, input_tensor: torch.Tensor, class_idx: int
) -> np.ndarray:
    """
    Compute a Grad-CAM heatmap for the given class index.
    Returns a numpy array normalized to [0, 1].
    """
    activations = []
    gradients = []

    def forward_hook(_module: nn.Module, _inputs, output):
        activations.append(output.detach())

    def backward_hook(_module: nn.Module, grad_input, grad_output):
        gradients.append(grad_output[0].detach())

    fh = target_layer.register_forward_hook(forward_hook)
    bh = target_layer.register_full_backward_hook(backward_hook)

    model.zero_grad(set_to_none=True)
    output = model(input_tensor)
    score = output[:, class_idx].squeeze()
    score.backward()

    fh.remove()
    bh.remove()

    if not gradients or not activations:
        raise RuntimeError("Failed to collect gradients/activations for Grad-CAM.")

    grad = gradients[0]
    act = activations[0]

    weights = grad.mean(dim=(2, 3), keepdim=True)
    cam = torch.relu((weights * act).sum(dim=1))

    cam = cam - cam.min()
    cam = cam / (cam.max() + 1e-8)
    heatmap = cam.squeeze().cpu().numpy()
    heatmap = cv2.resize(heatmap, (224, 224))
    return np.clip(heatmap, 0.0, 1.0)
