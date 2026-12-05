# FILE: src/models/classifier.py
"""Acoustic pipe leak classifier wrapping lightweight 2D CNN backbones."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

from src.config import CLASSES, N_MELS, SR

logger = logging.getLogger(__name__)

SUPPORTED_BACKBONES: tuple[str, ...] = ("resnet18", "mobilenet_v2")
HUMAN_REVIEW_THRESHOLD: float = 0.65


def _build_adapted_conv1(old_conv: nn.Conv2d, pretrained: bool) -> nn.Conv2d:
    """Create a 1-channel Conv2d layer matching an RGB Conv2d layer's geometry.

    When ``pretrained`` is True, initializes weights by averaging the source
    RGB filters across the input channel dimension.
    """
    new_conv = nn.Conv2d(
        in_channels=1,
        out_channels=old_conv.out_channels,
        kernel_size=old_conv.kernel_size,
        stride=old_conv.stride,
        padding=old_conv.padding,
        dilation=old_conv.dilation,
        groups=old_conv.groups,
        bias=old_conv.bias is not None,
        padding_mode=old_conv.padding_mode,
    )
    if pretrained:
        with torch.no_grad():
            new_conv.weight.copy_(old_conv.weight.mean(dim=1, keepdim=True))
            if old_conv.bias is not None and new_conv.bias is not None:
                new_conv.bias.copy_(old_conv.bias)
    return new_conv


def _load_backbone_with_fallback(
    backbone: str,
    pretrained: bool,
) -> tuple[nn.Module, bool]:
    """Instantiate a torchvision backbone, falling back to random init if offline."""
    if backbone == "resnet18":
        if pretrained:
            try:
                net = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
                return net, True
            except Exception as exc:  # pragma: no cover - offline fallback
                logger.warning(
                    "Could not load pretrained weights for resnet18 (%s); "
                    "falling back to pretrained=False.",
                    exc,
                )
        return models.resnet18(weights=None), False

    if backbone == "mobilenet_v2":
        if pretrained:
            try:
                net = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)
                return net, True
            except Exception as exc:  # pragma: no cover - offline fallback
                logger.warning(
                    "Could not load pretrained weights for mobilenet_v2 (%s); "
                    "falling back to pretrained=False.",
                    exc,
                )
        return models.mobilenet_v2(weights=None), False

    raise ValueError(
        f"Unsupported backbone '{backbone}'. Choose from {SUPPORTED_BACKBONES}."
    )


class ZhylyPulseCNN(nn.Module):
    """Log-Mel spectrogram classifier for acoustic pipe leak detection.

    Args:
        num_classes: Number of target acoustic leak classes.
        backbone: Backbone architecture name (``"resnet18"`` or ``"mobilenet_v2"``).
        pretrained: Whether to initialize from ImageNet weights (automatically
            falls back to random initialization if offline).
    """

    def __init__(
        self,
        num_classes: int = 5,
        backbone: str = "resnet18",
        pretrained: bool = False,
    ) -> None:
        super().__init__()
        if num_classes < 1:
            raise ValueError(f"num_classes must be positive, got {num_classes}.")

        self.num_classes: int = num_classes
        self.backbone_name: str = backbone
        self.classes: list[str] = list(CLASSES[:num_classes])
        self.sr: int = int(SR)
        self.n_mels: int = int(N_MELS)
        self.checkpoint_meta: dict[str, Any] = {}

        encoder, used_pretrained = _load_backbone_with_fallback(backbone, pretrained)
        self.pretrained_loaded: bool = used_pretrained

        if backbone == "resnet18":
            encoder.conv1 = _build_adapted_conv1(encoder.conv1, used_pretrained)
            in_features = int(encoder.fc.in_features)
            encoder.fc = nn.Sequential(
                nn.Dropout(p=0.3),
                nn.Linear(in_features, num_classes),
            )
        elif backbone == "mobilenet_v2":
            first_conv = encoder.features[0][0]
            if not isinstance(first_conv, nn.Conv2d):
                raise RuntimeError("Unexpected MobileNetV2 stem layer structure.")
            encoder.features[0][0] = _build_adapted_conv1(first_conv, used_pretrained)
            last_linear = encoder.classifier[-1]
            if not isinstance(last_linear, nn.Linear):
                raise RuntimeError("Unexpected MobileNetV2 classifier head structure.")
            in_features = int(last_linear.in_features)
            encoder.classifier = nn.Sequential(
                nn.Dropout(p=0.3),
                nn.Linear(in_features, num_classes),
            )

        self.encoder: nn.Module = encoder

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute raw class logits from a batch of single-channel spectrograms.

        Args:
            x: Tensor of shape ``(B, 1, 64, 126)`` or ``(B, 64, 126)``.

        Returns:
            Logits tensor of shape ``(B, num_classes)``.
        """
        if x.ndim == 3:
            x = x.unsqueeze(1)
        if x.ndim != 4 or x.shape[1] != 1:
            raise ValueError(
                f"Expected input tensor of shape (B, 1, H, W), got {tuple(x.shape)}."
            )
        return self.encoder(x)

    def get_target_layer(self) -> nn.Module:
        """Return the last convolutional block suitable for Grad-CAM."""
        if self.backbone_name == "resnet18":
            return self.encoder.layer4[-1]  # type: ignore[index, return-value]
        if self.backbone_name == "mobilenet_v2":
            return self.encoder.features[-1]  # type: ignore[index, return-value]
        raise ValueError(f"Unsupported backbone '{self.backbone_name}'.")

    @torch.no_grad()
    def predict_proba(
        self,
        x_tensor: torch.Tensor,
        temperature: float = 1.0,
    ) -> dict[str, Any]:
        """Run temperature-scaled inference and return calibrated predictions.

        Args:
            x_tensor: Single spectrogram ``(64, 126)`` / ``(1, 64, 126)`` /
                ``(1, 1, 64, 126)`` or batch ``(B, 1, 64, 126)``.
            temperature: Positive softmax temperature scaling factor.

        Returns:
            Dictionary with keys ``"probabilities"``, ``"pred_idx"``,
            ``"confidence"``, and ``"needs_human_review"`` (True when
            ``max_prob < 0.65``). Single-sample inputs return scalar values and
            a 1D probability array; batched inputs (``B > 1``) return lists and
            a 2D probability array.
        """
        if temperature <= 0.0:
            raise ValueError(f"temperature must be > 0, got {temperature}.")

        single_sample = False
        x = x_tensor
        if x.ndim == 2:
            x = x.unsqueeze(0).unsqueeze(0)
            single_sample = True
        elif x.ndim == 3:
            if x.shape[0] == 1:
                x = x.unsqueeze(0)
                single_sample = True
            else:
                x = x.unsqueeze(1)
        elif x.ndim == 4:
            single_sample = x.shape[0] == 1
        else:
            raise ValueError(
                f"Expected 2D, 3D, or 4D spectrogram tensor, got shape {tuple(x.shape)}."
            )

        device = next(self.parameters()).device
        was_training = self.training
        self.eval()
        try:
            logits = self.forward(x.to(device=device, dtype=torch.float32))
            probs = F.softmax(logits / float(temperature), dim=-1).cpu().numpy()
        finally:
            if was_training:
                self.train()

        pred_indices = np.argmax(probs, axis=-1)
        max_probs = np.max(probs, axis=-1)

        if single_sample:
            confidence = float(max_probs[0])
            return {
                "probabilities": probs[0].astype(np.float32),
                "pred_idx": int(pred_indices[0]),
                "confidence": confidence,
                "needs_human_review": bool(confidence < HUMAN_REVIEW_THRESHOLD),
            }

        confidences = [float(p) for p in max_probs]
        return {
            "probabilities": probs.astype(np.float32),
            "pred_idx": [int(idx) for idx in pred_indices],
            "confidence": confidences,
            "needs_human_review": [bool(p < HUMAN_REVIEW_THRESHOLD) for p in confidences],
        }


def load_model(
    ckpt_path: str | Path,
    device: str | torch.device = "cpu",
) -> ZhylyPulseCNN:
    """Safely load a trained ``ZhylyPulseCNN`` checkpoint across PyTorch 2.x.

    Args:
        ckpt_path: Filesystem path to the ``.pt`` checkpoint file.
        device: Target PyTorch device string or ``torch.device``.

    Returns:
        Loaded ``ZhylyPulseCNN`` instance placed on ``device`` in eval mode.
    """
    resolved_path = Path(ckpt_path)
    if not resolved_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found at '{resolved_path}'.")

    torch_device = torch.device(device)
    try:
        checkpoint: dict[str, Any] = torch.load(
            resolved_path,
            map_location=torch_device,
            weights_only=False,
        )
    except TypeError:
        checkpoint = torch.load(resolved_path, map_location=torch_device)

    if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
        raise ValueError(
            f"Invalid checkpoint format at '{resolved_path}': "
            "expected dict containing 'model_state_dict'."
        )

    classes = list(checkpoint.get("classes", CLASSES))
    backbone = str(checkpoint.get("backbone", "resnet18"))

    model = ZhylyPulseCNN(
        num_classes=len(classes),
        backbone=backbone,
        pretrained=False,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.classes = classes
    model.sr = int(checkpoint.get("sr", SR))
    model.n_mels = int(checkpoint.get("n_mels", N_MELS))
    model.checkpoint_meta = {
        "classes": classes,
        "backbone": backbone,
        "val_f1": float(checkpoint.get("val_f1", 0.0)),
        "sr": model.sr,
        "n_mels": model.n_mels,
    }
    model.to(torch_device)
    model.eval()
    return model