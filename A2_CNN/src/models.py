"""ResNet-18 style CNN for CIFAR-10."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
import torch.nn as nn


def make_norm(norm: str, channels: int) -> nn.Module:
    """Build a normalization layer: batch / group / layer / none."""
    if norm == "batch":
        return nn.BatchNorm2d(channels)
    if norm == "group":
        groups = 8 if channels % 8 == 0 else 4 if channels % 4 == 0 else 1
        return nn.GroupNorm(groups, channels)
    if norm == "layer":
        # GroupNorm with a single group is LayerNorm over (C, H, W).
        return nn.GroupNorm(1, channels)
    if norm == "none":
        return nn.Identity()
    raise ValueError(f"Unknown norm '{norm}', expected batch/group/layer/none")


def _init_weights(module: nn.Module) -> None:
    if isinstance(module, nn.Conv2d):
        nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, (nn.BatchNorm2d, nn.GroupNorm)):
        if module.weight is not None:
            nn.init.ones_(module.weight)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, nn.Linear):
        nn.init.kaiming_normal_(module.weight, mode="fan_in", nonlinearity="relu")
        nn.init.zeros_(module.bias)


class BasicBlock(nn.Module):
    """Residual block: two k×k convolutions with normalization and a shortcut."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 1,
        kernel_size: int = 3,
        norm: str = "batch",
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        has_norm = norm != "none"
        padding = kernel_size // 2
        self.conv1 = nn.Conv2d(
            in_channels, out_channels, kernel_size, stride, padding, bias=not has_norm
        )
        self.norm1 = make_norm(norm, out_channels)
        self.conv2 = nn.Conv2d(
            out_channels, out_channels, kernel_size, 1, padding, bias=not has_norm
        )
        self.norm2 = make_norm(norm, out_channels)
        self.dropout = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()

        if stride != 1 or in_channels != out_channels:
            self.shortcut: nn.Module = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride, bias=not has_norm),
                make_norm(norm, out_channels),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.relu(self.norm1(self.conv1(x)))
        out = self.dropout(out)
        out = self.norm2(self.conv2(out))
        return torch.relu(out + self.shortcut(x))


class ResNetCIFAR(nn.Module):
    """ResNet-18 architecture adapted to 32×32 CIFAR-10 images."""

    def __init__(
        self,
        width: int = 32,
        blocks: Sequence[int] = (2, 2, 2, 2),
        kernel_size: int = 3,
        norm: str = "batch",
        dropout: float = 0.0,
        num_classes: int = 10,
    ) -> None:
        super().__init__()
        if len(blocks) != 4:
            raise ValueError("blocks must contain four stage depths")
        if kernel_size < 1 or kernel_size % 2 == 0:
            raise ValueError("kernel_size must be a positive odd integer")

        self.width = int(width)
        self.blocks = tuple(int(b) for b in blocks)
        self.kernel_size = int(kernel_size)
        self.norm = norm
        self.dropout = float(dropout)
        has_norm = norm != "none"

        self.in_channels = self.width
        self.conv1 = nn.Conv2d(
            3, self.width, kernel_size, 1, kernel_size // 2, bias=not has_norm
        )
        self.norm1 = make_norm(norm, self.width)
        self.relu = nn.ReLU(inplace=True)

        widths = [self.width, self.width * 2, self.width * 4, self.width * 8]
        self.layer1 = self._make_layer(widths[0], self.blocks[0], stride=1)
        self.layer2 = self._make_layer(widths[1], self.blocks[1], stride=2)
        self.layer3 = self._make_layer(widths[2], self.blocks[2], stride=2)
        self.layer4 = self._make_layer(widths[3], self.blocks[3], stride=2)

        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Dropout(self.dropout), nn.Linear(widths[-1], num_classes)
        )
        self.apply(_init_weights)

    def _make_layer(self, out_channels: int, num_blocks: int, stride: int) -> nn.Sequential:
        if num_blocks < 1:
            raise ValueError("each stage must contain at least one block")
        layers = [
            BasicBlock(
                self.in_channels,
                out_channels,
                stride=stride,
                kernel_size=self.kernel_size,
                norm=self.norm,
                dropout=self.dropout,
            )
        ]
        self.in_channels = out_channels
        for _ in range(1, num_blocks):
            layers.append(
                BasicBlock(
                    out_channels,
                    out_channels,
                    stride=1,
                    kernel_size=self.kernel_size,
                    norm=self.norm,
                    dropout=self.dropout,
                )
            )
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.relu(self.norm1(self.conv1(x)))
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.pool(x)
        return self.classifier(x)


RESNET_PRESETS: dict[str, dict[str, Any]] = {
    "resnet18": {"width": 64, "blocks": (2, 2, 2, 2)},
    "resnet18_w32": {"width": 32, "blocks": (2, 2, 2, 2)},
}


def build_model(config: dict[str, Any]) -> nn.Module:
    """Construct a model from the experiment config."""
    arch = str(config.get("arch", "resnet18_w32")).lower()
    if arch not in RESNET_PRESETS:
        raise ValueError(
            f"Unknown architecture '{arch}', expected {', '.join(RESNET_PRESETS)}"
        )
    preset = RESNET_PRESETS[arch]
    return ResNetCIFAR(
        width=int(preset["width"]),
        blocks=tuple(preset["blocks"]),
        kernel_size=int(config.get("kernel_size", 3)),
        norm=str(config.get("norm", "batch")),
        dropout=float(config.get("dropout", 0.0)),
        num_classes=int(config.get("num_classes", 10)),
    )


def count_parameters(model: nn.Module, trainable_only: bool = True) -> int:
    return sum(
        p.numel() for p in model.parameters() if p.requires_grad or not trainable_only
    )
