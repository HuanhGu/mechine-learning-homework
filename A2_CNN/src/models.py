"""Configurable CNN and CIFAR-style ResNet models."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
import torch.nn as nn


def make_norm(norm: str, channels: int) -> nn.Module:
    """Build a normalization layer.

    batch: BatchNorm2d; group: GroupNorm; layer: LayerNorm over (C,H,W);
    instance: InstanceNorm2d; none: Identity.
    """
    if norm == "batch":
        return nn.BatchNorm2d(channels)
    if norm == "group":
        groups = 8 if channels % 8 == 0 else 4 if channels % 4 == 0 else 1
        return nn.GroupNorm(groups, channels)
    if norm == "layer":
        # GroupNorm with a single group normalizes over (C, H, W) per sample,
        # which is equivalent to LayerNorm for image feature maps.
        return nn.GroupNorm(1, channels)
    if norm == "instance":
        return nn.InstanceNorm2d(channels, affine=True)
    if norm == "none":
        return nn.Identity()
    raise ValueError(
        f"Unknown norm '{norm}', expected batch/group/layer/instance/none"
    )


def _init_weights(module: nn.Module) -> None:
    if isinstance(module, nn.Conv2d):
        nn.init.kaiming_normal_(
            module.weight, mode="fan_out", nonlinearity="relu"
        )
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, (nn.BatchNorm2d, nn.GroupNorm, nn.InstanceNorm2d)):
        if module.weight is not None:
            nn.init.ones_(module.weight)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, nn.Linear):
        nn.init.kaiming_normal_(module.weight, mode="fan_in", nonlinearity="relu")
        nn.init.zeros_(module.bias)


class SimpleCNN(nn.Module):
    """VGG-style configurable CNN with optional Dropout and normalization."""

    def __init__(
        self,
        channels: Sequence[int] = (32, 64, 128),
        blocks_per_stage: int = 2,
        kernel_size: int = 3,
        dropout: float = 0.0,
        norm: str = "batch",
        num_classes: int = 10,
    ) -> None:
        super().__init__()
        if blocks_per_stage < 1:
            raise ValueError("blocks_per_stage must be >= 1")
        if kernel_size < 1 or kernel_size % 2 == 0:
            raise ValueError("kernel_size must be a positive odd integer")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        if len(channels) < 1:
            raise ValueError("channels must contain at least one stage")

        self.channels = tuple(int(c) for c in channels)
        self.blocks_per_stage = int(blocks_per_stage)
        self.kernel_size = int(kernel_size)
        self.dropout = float(dropout)
        self.norm = norm

        has_norm = norm != "none"
        padding = kernel_size // 2
        layers: list[nn.Module] = []
        in_channels = 3
        for out_channels in self.channels:
            for _ in range(self.blocks_per_stage):
                layers.extend(
                    [
                        nn.Conv2d(
                            in_channels,
                            out_channels,
                            kernel_size,
                            padding=padding,
                            bias=not has_norm,
                        ),
                        make_norm(norm, out_channels),
                        nn.ReLU(inplace=True),
                    ]
                )
                in_channels = out_channels
            layers.append(nn.MaxPool2d(2))
            if dropout > 0:
                layers.append(nn.Dropout2d(dropout))

        self.features = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(in_channels, num_classes),
        )
        self.apply(_init_weights)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pool(x)
        return self.classifier(x)


class BasicBlock(nn.Module):
    """Residual block for CIFAR-sized inputs (two 3x3 convolutions)."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 1,
        norm: str = "batch",
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        has_norm = norm != "none"
        self.conv1 = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            stride=stride,
            padding=1,
            bias=not has_norm,
        )
        self.norm1 = make_norm(norm, out_channels)
        self.conv2 = nn.Conv2d(
            out_channels,
            out_channels,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=not has_norm,
        )
        self.norm2 = make_norm(norm, out_channels)
        self.dropout = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()

        if stride != 1 or in_channels != out_channels:
            self.shortcut: nn.Module = nn.Sequential(
                nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=1,
                    stride=stride,
                    bias=not has_norm,
                ),
                make_norm(norm, out_channels),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.relu(self.norm1(self.conv1(x)))
        out = self.dropout(out)
        out = self.norm2(self.conv2(out))
        out = out + self.shortcut(x)
        return torch.relu(out)


class ResNetCIFAR(nn.Module):
    """ResNet-18/34-style network for 32x32 CIFAR-10 images."""

    def __init__(
        self,
        width: int = 64,
        blocks: Sequence[int] = (2, 2, 2, 2),
        norm: str = "batch",
        dropout: float = 0.0,
        num_classes: int = 10,
    ) -> None:
        super().__init__()
        if len(blocks) != 4:
            raise ValueError("blocks must contain four stage depths")
        if width < 1:
            raise ValueError("width must be positive")
        self.width = int(width)
        self.blocks = tuple(int(b) for b in blocks)
        self.norm = norm
        self.dropout = float(dropout)

        has_norm = norm != "none"
        self.in_channels = self.width
        self.conv1 = nn.Conv2d(
            3, self.width, kernel_size=3, stride=1, padding=1, bias=not has_norm
        )
        self.norm1 = make_norm(norm, self.width)
        self.relu = nn.ReLU(inplace=True)

        widths = [self.width, self.width * 2, self.width * 4, self.width * 8]
        strides = [1, 2, 2, 2]
        self.layer1 = self._make_layer(widths[0], self.blocks[0], strides[0])
        self.layer2 = self._make_layer(widths[1], self.blocks[1], strides[1])
        self.layer3 = self._make_layer(widths[2], self.blocks[2], strides[2])
        self.layer4 = self._make_layer(widths[3], self.blocks[3], strides[3])

        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(self.dropout),
            nn.Linear(widths[-1], num_classes),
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


# Preset definitions used by configs / experiments.
RESNET_PRESETS: dict[str, dict[str, Any]] = {
    "resnet18": {"width": 64, "blocks": (2, 2, 2, 2)},
    "resnet34": {"width": 64, "blocks": (3, 4, 6, 3)},
    "resnet18_w32": {"width": 32, "blocks": (2, 2, 2, 2)},
    "resnet34_w32": {"width": 32, "blocks": (3, 4, 6, 3)},
}


def build_model(config: dict[str, Any]) -> nn.Module:
    """Construct a model from the experiment config."""
    arch = str(config.get("arch", "simplecnn")).lower()
    dropout = float(config.get("dropout", 0.0))
    norm = str(config.get("norm", "batch"))

    if arch in {"simplecnn", "cnn"}:
        return SimpleCNN(
            channels=tuple(config.get("channels", (32, 64, 128))),
            blocks_per_stage=int(config.get("blocks_per_stage", 2)),
            kernel_size=int(config.get("kernel_size", 3)),
            dropout=dropout,
            norm=norm,
            num_classes=int(config.get("num_classes", 10)),
        )

    if arch in RESNET_PRESETS or arch == "resnet":
        if arch == "resnet":
            preset = config.get("resnet_preset", "resnet18")
        else:
            preset = arch
        p = RESNET_PRESETS.get(preset, RESNET_PRESETS["resnet18"])
        width_value = config.get("resnet_width")
        blocks_value = config.get("resnet_blocks")
        width = int(p["width"] if width_value is None else width_value)
        blocks = tuple(p["blocks"] if blocks_value is None else blocks_value)
        return ResNetCIFAR(
            width=width,
            blocks=blocks,
            norm=norm,
            dropout=dropout,
            num_classes=int(config.get("num_classes", 10)),
        )

    raise ValueError(f"Unknown architecture '{arch}'")


def count_parameters(model: nn.Module, trainable_only: bool = True) -> int:
    return sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad or not trainable_only
    )
