# FILE: src/models/gradcam.py
"""Gradient-weighted Class Activation Mapping (Grad-CAM) for Log-Mel spectrograms."""

from __future__ import annotations

from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.hooks import RemovableHandle

from src.config import N_MELS

TARGET_TIME_FRAMES: int = 126
EPSILON: float = 1e-8


class SpectrogramGradCAM:
    """Compute ReLU-weighted Grad-CAM heatmaps over ``(64, 126)`` spectrograms.

    Hooks are registered only for the duration of ``generate`` and removed in a
    ``finally`` block to guarantee zero reference leaks on the target module.

    Args:
        model: Trained PyTorch classification model.
        target_layer: Convolutional module whose feature maps and gradients are
            used to compute class activation maps.
    """

    def __init__(self, model: nn.Module, target_layer: nn.Module) -> None:
        self.model: nn.Module = model
        self.target_layer: nn.Module = target_layer
        self._activations: Optional[torch.Tensor] = None
        self._gradients: Optional[torch.Tensor] = None
        self._handles: list[RemovableHandle] = []

    def _forward_hook(
        self,
        _module: nn.Module,
        _inputs: tuple[torch.Tensor, ...],
        output: torch.Tensor,
    ) -> None:
        self._activations = output.detach()

    def _backward_hook(
        self,
        _module: nn.Module,
        _grad_input: tuple[Optional[torch.Tensor], ...],
        grad_output: tuple[Optional[torch.Tensor], ...],
    ) -> None:
        if grad_output and grad_output[0] is not None:
            self._gradients = grad_output[0].detach()

    def _register_hooks(self) -> None:
        self.remove_hooks()
        self._handles = [
            self.target_layer.register_forward_hook(self._forward_hook),
            self.target_layer.register_full_backward_hook(self._backward_hook),
        ]

    def remove_hooks(self) -> None:
        """Detach any active forward/backward hooks and release cached tensors."""
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        self._activations = None
        self._gradients = None

    def __enter__(self) -> SpectrogramGradCAM:
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        self.remove_hooks()

    def __del__(self) -> None:
        self.remove_hooks()

    def generate(
        self,
        input_tensor: torch.Tensor,
        class_idx: Optional[int] = None,
    ) -> np.ndarray:
        """Generate a normalized Grad-CAM heatmap of shape ``(64, 126)`` in ``[0, 1]``.

        Args:
            input_tensor: Input spectrogram tensor of shape ``(1, 1, 64, 126)``,
                ``(1, 64, 126)``, or ``(64, 126)``.
            class_idx: Target class index to explain. If ``None``, explains the
                model's top predicted class.

        Returns:
            Float32 NumPy array of shape ``(64, 126)`` normalized to ``[0.0, 1.0]``.
        """
        x = input_tensor
        if x.ndim == 2:
            x = x.unsqueeze(0).unsqueeze(0)
        elif x.ndim == 3:
            x = x.unsqueeze(0)
        elif x.ndim != 4 or x.shape[0] != 1:
            raise ValueError(
                "SpectrogramGradCAM expects a single input spectrogram of shape "
                f"(1, 1, 64, 126), (1, 64, 126), or (64, 126); got {tuple(x.shape)}."
            )

        device = next(self.model.parameters()).device
        was_training = self.model.training
        self.model.eval()
        self._register_hooks()

        try:
            with torch.enable_grad():
                x_grad = x.detach().to(device=device, dtype=torch.float32).requires_grad_(True)
                self.model.zero_grad(set_to_none=True)

                logits = self.model(x_grad)
                target_idx = (
                    int(logits.argmax(dim=1).item())
                    if class_idx is None
                    else int(class_idx)
                )
                if not (0 <= target_idx < logits.shape[1]):
                    raise IndexError(
                        f"class_idx {target_idx} out of range for {logits.shape[1]} classes."
                    )

                score = logits[0, target_idx]
                score.backward()

            if self._activations is None or self._gradients is None:
                raise RuntimeError(
                    "Failed to capture activations or gradients from target_layer."
                )

            weights = self._gradients.mean(dim=(2, 3), keepdim=True)
            cam = F.relu((weights * self._activations).sum(dim=1, keepdim=True))
            cam_upsampled = F.interpolate(
                cam,
                size=(int(N_MELS), TARGET_TIME_FRAMES),
                mode="bilinear",
                align_corners=False,
            )

            heatmap = cam_upsampled.squeeze(0).squeeze(0).cpu().numpy().astype(np.float32)
            min_val = float(heatmap.min())
            max_val = float(heatmap.max())
            denom = max_val - min_val
            if denom > EPSILON:
                heatmap = (heatmap - min_val) / denom
            else:
                heatmap = np.zeros((int(N_MELS), TARGET_TIME_FRAMES), dtype=np.float32)

            return np.clip(heatmap, 0.0, 1.0).astype(np.float32)
        finally:
            self.model.zero_grad(set_to_none=True)
            self.remove_hooks()
            if was_training:
                self.model.train()