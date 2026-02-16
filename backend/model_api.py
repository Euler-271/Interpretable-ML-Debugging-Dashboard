"""
Model API — Wraps pretrained image classifiers for inference.

Supports:
- Pretrained ResNet18/ResNet50/VGG16 via ``from_pretrained()``
- Custom checkpoint loading via ``from_checkpoint()``
- Embedding extraction from the penultimate layer
"""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import models, transforms

# ---------------------------------------------------------------------------
# ImageNet class labels (fetched once, cached locally)
# ---------------------------------------------------------------------------

_LABELS_URL = (
    "https://raw.githubusercontent.com/anishathalye/imagenet-simple-labels/"
    "master/imagenet-simple-labels.json"
)
_LABELS_CACHE = Path(__file__).resolve().parent / "_imagenet_labels.json"

# Supported architectures for factory methods
_ARCH_MAP = {
    "resnet18": (models.resnet18, models.ResNet18_Weights.DEFAULT),
    "resnet50": (models.resnet50, models.ResNet50_Weights.DEFAULT),
    "vgg16": (models.vgg16, models.VGG16_Weights.DEFAULT),
}

# Best Grad-CAM target layer per architecture
GRADCAM_LAYERS = {
    "resnet18": "layer4",
    "resnet50": "layer4",
    "vgg16": "features.29",
}


def _load_imagenet_labels() -> list[str]:
    """Return the 1000 ImageNet class labels as a list of strings."""
    if _LABELS_CACHE.exists():
        with open(_LABELS_CACHE, "r") as f:
            return json.load(f)
    try:
        with urllib.request.urlopen(_LABELS_URL, timeout=10) as resp:
            labels = json.loads(resp.read().decode())
        with open(_LABELS_CACHE, "w") as f:
            json.dump(labels, f)
        return labels
    except Exception:
        return [f"class_{i}" for i in range(1000)]


# ---------------------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------------------

IMAGENET_TRANSFORM = transforms.Compose(
    [
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ]
)


def preprocess_image(image: Image.Image) -> torch.Tensor:
    """Convert a PIL Image to a batch-ready tensor (1, 3, 224, 224)."""
    if image.mode != "RGB":
        image = image.convert("RGB")
    return IMAGENET_TRANSFORM(image).unsqueeze(0)


# ---------------------------------------------------------------------------
# ModelAPI
# ---------------------------------------------------------------------------


class ModelAPI:
    """Wrapper around a pretrained image classifier.

    Parameters
    ----------
    device : str, optional
        ``"cpu"`` or ``"cuda"``.
    """

    def __init__(self, device: Optional[str] = None) -> None:
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        self.model.to(self.device).eval()
        self.labels: list[str] = _load_imagenet_labels()
        self.arch_name: str = "resnet18"

    # ------------------------------------------------------------------
    # Factory methods
    # ------------------------------------------------------------------

    @classmethod
    def from_pretrained(cls, arch_name: str, device: Optional[str] = None) -> "ModelAPI":
        """Create a ModelAPI from a named pretrained architecture.

        Supported: ``"resnet18"``, ``"resnet50"``, ``"vgg16"``.
        """
        if arch_name not in _ARCH_MAP:
            raise ValueError(f"Unsupported architecture '{arch_name}'. Choose from {list(_ARCH_MAP)}")
        instance = cls.__new__(cls)
        instance.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        model_fn, weights = _ARCH_MAP[arch_name]
        instance.model = model_fn(weights=weights)
        instance.model.to(instance.device).eval()
        instance.labels = _load_imagenet_labels()
        instance.arch_name = arch_name
        return instance

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str,
        arch_name: str = "resnet18",
        num_classes: int = 1000,
        labels: Optional[list[str]] = None,
        device: Optional[str] = None,
    ) -> "ModelAPI":
        """Load a custom checkpoint.

        Parameters
        ----------
        checkpoint_path : str
            Path to a ``.pt`` or ``.pth`` file containing ``state_dict``.
        arch_name : str
            Architecture name (must be in ``_ARCH_MAP``).
        num_classes : int
            Number of output classes (adjusts the final FC layer).
        labels : list[str], optional
            Class labels.  Falls back to ``class_0 .. class_N``.
        """
        if arch_name not in _ARCH_MAP:
            raise ValueError(f"Unsupported architecture '{arch_name}'. Choose from {list(_ARCH_MAP)}")

        instance = cls.__new__(cls)
        instance.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

        model_fn, _ = _ARCH_MAP[arch_name]
        model = model_fn(weights=None)

        # Adjust final FC for custom num_classes
        if arch_name.startswith("resnet"):
            if model.fc.out_features != num_classes:
                model.fc = torch.nn.Linear(model.fc.in_features, num_classes)
        elif arch_name == "vgg16":
            if model.classifier[-1].out_features != num_classes:
                model.classifier[-1] = torch.nn.Linear(
                    model.classifier[-1].in_features, num_classes
                )

        state_dict = torch.load(checkpoint_path, map_location=instance.device, weights_only=True)
        model.load_state_dict(state_dict)
        model.to(instance.device).eval()

        instance.model = model
        instance.arch_name = arch_name
        instance.labels = labels or [f"class_{i}" for i in range(num_classes)]
        return instance

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def predict(self, x: torch.Tensor) -> int:
        """Return the predicted class index."""
        with torch.no_grad():
            logits = self.model(x.to(self.device))
        return int(logits.argmax(dim=1).item())

    def predict_proba(self, x: torch.Tensor) -> np.ndarray:
        """Return softmax probabilities as a NumPy array."""
        with torch.no_grad():
            logits = self.model(x.to(self.device))
        return F.softmax(logits, dim=1).cpu().numpy().flatten()

    def get_label(self, class_idx: int) -> str:
        """Return the human-readable label for a class index."""
        if 0 <= class_idx < len(self.labels):
            return self.labels[class_idx]
        return f"class_{class_idx}"

    def get_top_k(self, x: torch.Tensor, k: int = 5) -> list[tuple[str, float]]:
        """Return the top-*k* ``(label, probability)`` pairs."""
        probs = self.predict_proba(x)
        top_k_idx = probs.argsort()[::-1][:k]
        return [(self.get_label(int(i)), float(probs[i])) for i in top_k_idx]

    def get_gradcam_layer(self) -> str:
        """Return the recommended Grad-CAM target layer for this architecture."""
        return GRADCAM_LAYERS.get(self.arch_name, "layer4")

    # ------------------------------------------------------------------
    # Embedding extraction (penultimate layer)
    # ------------------------------------------------------------------

    def extract_embedding(self, x: torch.Tensor) -> np.ndarray:
        """Extract the penultimate-layer embedding vector.

        For ResNet: hooks ``avgpool`` (512-d for ResNet18, 2048-d for ResNet50).
        For VGG16: hooks ``classifier.5`` (4096-d).

        Returns
        -------
        np.ndarray
            1-D embedding vector.
        """
        embeddings: list[torch.Tensor] = []

        if self.arch_name.startswith("resnet"):
            target = dict(self.model.named_modules())["avgpool"]
        elif self.arch_name == "vgg16":
            target = dict(self.model.named_modules())["classifier.5"]
        else:
            target = dict(self.model.named_modules())["avgpool"]

        def _hook(_module, _input, output):
            embeddings.append(output.detach())

        handle = target.register_forward_hook(_hook)
        try:
            with torch.no_grad():
                self.model(x.to(self.device))
        finally:
            handle.remove()

        return embeddings[0].cpu().numpy().flatten()
