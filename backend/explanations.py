"""
Explanation Engine — Multiple attribution methods for visual interpretability.

Provides:
- generate_gradcam()             — Grad-CAM heatmap from a target conv layer.
- generate_saliency_map()        — Vanilla gradient-based saliency.
- generate_integrated_gradients() — Integrated Gradients from a black baseline.
- overlay_heatmap()              — Blends any heatmap onto the original image.
"""

from __future__ import annotations

from typing import Optional

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


# ---------------------------------------------------------------------------
# Grad-CAM
# ---------------------------------------------------------------------------


def generate_gradcam(
    model: torch.nn.Module,
    input_tensor: torch.Tensor,
    target_class: Optional[int] = None,
    target_layer_name: str = "layer4",
) -> np.ndarray:
    """Compute a Grad-CAM heatmap for *input_tensor*.

    Parameters
    ----------
    model : torch.nn.Module
        A ResNet-style model.
    input_tensor : torch.Tensor
        Preprocessed image tensor of shape ``(1, C, H, W)``.
    target_class : int, optional
        Class index to explain.  When ``None`` the predicted class is used.
    target_layer_name : str
        Name of the convolutional layer to hook (default ``"layer4"``).

    Returns
    -------
    np.ndarray
        Heatmap of shape ``(H_input, W_input)`` with values in ``[0, 1]``.
    """
    target_layer = dict(model.named_modules()).get(target_layer_name)
    if target_layer is None:
        raise ValueError(f"Layer '{target_layer_name}' not found in model.")

    activations: list[torch.Tensor] = []
    gradients: list[torch.Tensor] = []

    def _fwd_hook(_module, _input, output):
        activations.append(output.detach())

    def _bwd_hook(_module, _grad_in, grad_out):
        gradients.append(grad_out[0].detach())

    fwd_handle = target_layer.register_forward_hook(_fwd_hook)
    bwd_handle = target_layer.register_full_backward_hook(_bwd_hook)

    try:
        model.zero_grad()
        input_tensor = input_tensor.requires_grad_(True)
        logits = model(input_tensor)

        if target_class is None:
            target_class = int(logits.argmax(dim=1).item())

        one_hot = torch.zeros_like(logits)
        one_hot[0, target_class] = 1.0
        logits.backward(gradient=one_hot, retain_graph=False)

        act = activations[0]
        grad = gradients[0]
        weights = grad.mean(dim=(2, 3), keepdim=True)
        cam = (weights * act).sum(dim=1, keepdim=True)
        cam = F.relu(cam)

        cam = F.interpolate(
            cam,
            size=input_tensor.shape[2:],
            mode="bilinear",
            align_corners=False,
        )
        cam = cam.squeeze().cpu().numpy()
        return _normalize(cam)

    finally:
        fwd_handle.remove()
        bwd_handle.remove()


# ---------------------------------------------------------------------------
# Saliency Map (vanilla gradient)
# ---------------------------------------------------------------------------


def generate_saliency_map(
    model: torch.nn.Module,
    input_tensor: torch.Tensor,
    target_class: Optional[int] = None,
) -> np.ndarray:
    """Compute a vanilla-gradient saliency map.

    Takes the gradient of the target class logit w.r.t. the input,
    then reduces across channels via max absolute value.

    Returns
    -------
    np.ndarray
        Heatmap of shape ``(H, W)`` with values in ``[0, 1]``.
    """
    model.zero_grad()
    inp = input_tensor.clone().requires_grad_(True)
    logits = model(inp)

    if target_class is None:
        target_class = int(logits.argmax(dim=1).item())

    one_hot = torch.zeros_like(logits)
    one_hot[0, target_class] = 1.0
    logits.backward(gradient=one_hot)

    # (1, C, H, W) -> take max abs across channels
    saliency = inp.grad.data.abs().squeeze(0).max(dim=0).values
    return _normalize(saliency.cpu().numpy())


# ---------------------------------------------------------------------------
# Integrated Gradients
# ---------------------------------------------------------------------------


def generate_integrated_gradients(
    model: torch.nn.Module,
    input_tensor: torch.Tensor,
    target_class: Optional[int] = None,
    steps: int = 50,
    baseline: Optional[torch.Tensor] = None,
) -> np.ndarray:
    """Compute Integrated Gradients from a baseline to *input_tensor*.

    Parameters
    ----------
    steps : int
        Number of interpolation steps (higher = more accurate, slower).
    baseline : torch.Tensor, optional
        Baseline input.  Defaults to a black (zero) image.

    Returns
    -------
    np.ndarray
        Heatmap of shape ``(H, W)`` with values in ``[0, 1]``.
    """
    if baseline is None:
        baseline = torch.zeros_like(input_tensor)

    # Determine target class from original input
    with torch.no_grad():
        logits = model(input_tensor)
        if target_class is None:
            target_class = int(logits.argmax(dim=1).item())

    # Accumulate scaled gradients
    scaled_grads = []
    diff = input_tensor - baseline

    for i in range(steps + 1):
        alpha = i / steps
        interpolated = baseline + alpha * diff
        interpolated = interpolated.clone().requires_grad_(True)

        model.zero_grad()
        logits = model(interpolated)

        one_hot = torch.zeros_like(logits)
        one_hot[0, target_class] = 1.0
        logits.backward(gradient=one_hot)

        scaled_grads.append(interpolated.grad.data.clone())

    # Trapezoidal approximation
    avg_grads = torch.stack(scaled_grads).mean(dim=0)
    ig = (diff * avg_grads).squeeze(0)  # (C, H, W)

    # Reduce across channels via max abs
    ig_map = ig.abs().max(dim=0).values
    return _normalize(ig_map.cpu().numpy())


# ---------------------------------------------------------------------------
# Overlay
# ---------------------------------------------------------------------------


def overlay_heatmap(
    heatmap: np.ndarray,
    original_image: Image.Image,
    alpha: float = 0.5,
    colormap: int = cv2.COLORMAP_JET,
) -> np.ndarray:
    """Blend a heatmap onto the original PIL image.

    Returns
    -------
    np.ndarray
        RGB overlay image of shape ``(H, W, 3)``.
    """
    img = np.array(original_image.convert("RGB"))
    img = cv2.resize(img, (heatmap.shape[1], heatmap.shape[0]))

    heatmap_colored = cv2.applyColorMap(
        (heatmap * 255).astype(np.uint8), colormap
    )
    heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)

    overlay = cv2.addWeighted(img, 1 - alpha, heatmap_colored, alpha, 0)
    return overlay


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------


def _normalize(arr: np.ndarray) -> np.ndarray:
    """Min-max normalise an array to [0, 1]."""
    mn, mx = arr.min(), arr.max()
    if mx - mn < 1e-8:
        return np.zeros_like(arr)
    return (arr - mn) / (mx - mn)
