"""Differentiable Reward Functions for Reward-Guided Diffusion Sampling.

Allows steering reverse diffusion trajectories toward custom objectives:
- Target brightness / luminance
- High contrast / edge crispness
- Structural symmetry
- Target classifier confidence score
"""

import abc
from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F


class BaseRewardFunction(nn.Module, abc.ABC):
    """Abstract base class for differentiable diffusion reward functions."""

    @abc.abstractmethod
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Compute reward for a batch of images.

        Args:
            images: Tensor in range [-1, 1] of shape (Batch, Channels, Height, Width)

        Returns:
            Scalar reward per batch element, shape (Batch,)
        """
        pass


class BrightnessReward(BaseRewardFunction):
    """Reward for steering image brightness toward a specified target value."""

    def __init__(self, target_brightness: float = 0.5):
        super().__init__()
        self.target = target_brightness

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        # Normalize from [-1, 1] to [0, 1]
        norm_img = (images + 1.0) / 2.0
        mean_val = norm_img.mean(dim=[1, 2, 3])
        # Maximize negative squared distance to target
        return -torch.pow(mean_val - self.target, 2)


class ContrastReward(BaseRewardFunction):
    """Reward for maximizing image contrast / dynamic range."""

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        norm_img = (images + 1.0) / 2.0
        std_val = norm_img.std(dim=[1, 2, 3])
        return std_val


class SymmetryReward(BaseRewardFunction):
    """Reward for bilateral (horizontal) structural symmetry."""

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        flipped = torch.flip(images, dims=[-1])
        # Negative MSE between image and horizontal flip
        mse = torch.mean((images - flipped) ** 2, dim=[1, 2, 3])
        return -mse


class ColorVibrancyReward(BaseRewardFunction):
    """Reward for multi-channel saturation and color intensity (for RGB images)."""

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        if images.shape[1] < 3:
            # Grayscale fallback: maximize variance
            return images.std(dim=[1, 2, 3])
        # Approximate saturation as max(R,G,B) - min(R,G,B)
        max_c, _ = torch.max(images, dim=1)
        min_c, _ = torch.min(images, dim=1)
        sat = (max_c - min_c).mean(dim=[1, 2])
        return sat


class ClassScoreReward(BaseRewardFunction):
    """Reward using an external classifier to maximize probability of a target class."""

    def __init__(self, classifier: nn.Module, target_class: int):
        super().__init__()
        self.classifier = classifier
        self.target_class = target_class

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        logits = self.classifier(images)
        log_probs = F.log_softmax(logits, dim=-1)
        return log_probs[:, self.target_class]
