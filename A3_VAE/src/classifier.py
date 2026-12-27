"""Auxiliary CIFAR-10 classifier used to evaluate conditional generation quality."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SmallCNN(nn.Module):
    """Compact BN-ReLU CNN (~1.4M parameters) trained from scratch on CIFAR-10.

    Used only as an automatic semantic evaluator of generated samples:
    - conditional models: fraction of samples whose predicted class equals
      the requested condition label;
    - unconditional models: predicted class distribution / entropy.
    It is never used for training the generative models.
    """

    def __init__(self, num_classes: int = 10):
        super().__init__()
        channels = 64

        def block(c_in: int, c_out: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Conv2d(c_in, c_out, 3, padding=1, bias=False),
                nn.BatchNorm2d(c_out),
                nn.ReLU(inplace=True),
            )

        self.features = nn.Sequential(
            block(3, channels),
            block(channels, channels),
            nn.MaxPool2d(2),  # 16x16
            block(channels, channels * 2),
            block(channels * 2, channels * 2),
            nn.MaxPool2d(2),  # 8x8
            block(channels * 2, channels * 4),
            block(channels * 4, channels * 4),
            nn.MaxPool2d(2),  # 4x4
            block(channels * 4, channels * 4),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )
        self.fc = nn.Linear(channels * 4, num_classes)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        # x in [0, 1]
        x = (x - 0.5) / 0.5
        return self.features(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.forward_features(x))


@torch.no_grad()
def classify_batch(model: SmallCNN, x: torch.Tensor):
    """Return probabilities and features for a batch of images in [0, 1]."""
    feats = model.forward_features(x)
    probs = F.softmax(model.fc(feats), dim=1)
    return probs, feats
