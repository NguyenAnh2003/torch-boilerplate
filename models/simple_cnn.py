"""A compact, dependency-free CNN — useful as a fast-iterating baseline."""

from __future__ import annotations

import torch.nn as nn
from omegaconf import DictConfig

from modules.utils.registry import register_model


class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )

    def forward(self, x):
        return self.net(x)


class SimpleCNN(nn.Module):
    def __init__(
        self, in_channels: int, base_channels: int, num_classes: int, dropout: float
    ):
        super().__init__()
        c = base_channels
        self.features = nn.Sequential(
            ConvBlock(in_channels, c),
            ConvBlock(c, c * 2),
            ConvBlock(c * 2, c * 4),
        )
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(c * 4, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        return self.head(x)


@register_model("simple_cnn")
def build_simple_cnn(cfg: DictConfig) -> nn.Module:
    return SimpleCNN(
        in_channels=cfg.in_channels,
        base_channels=cfg.base_channels,
        num_classes=cfg.num_classes,
        dropout=cfg.dropout,
    )
