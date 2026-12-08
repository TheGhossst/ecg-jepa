"""Wang's ResNet for time series, on an 8-lead ECG.

Three residual blocks. Each block is three convolutions with kernels 8, 5,
and 3, and channel counts 64, then 128, then 128. A recording is mean-pooled
to five superclass logits. This is the supervised ResNet baseline cited for
PTB-XL, not a JEPA encoder.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

KERNELS = (8, 5, 3)
CHANNELS = (64, 128, 128)


class SameConv1d(nn.Module):
    """Conv1d whose output time length matches the input, including even kernels."""

    def __init__(self, in_channels: int, out_channels: int, kernel: int):
        super().__init__()
        self.kernel = kernel
        self.conv = nn.Conv1d(in_channels, out_channels, kernel, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pad = self.kernel - 1
        x = F.pad(x, (pad // 2, pad - pad // 2))
        return self.conv(x)


class ResNetBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernels: tuple[int, ...] = KERNELS):
        super().__init__()
        layers: list[nn.Module] = []
        channels = in_channels
        for index, kernel in enumerate(kernels):
            layers.append(SameConv1d(channels, out_channels, kernel))
            layers.append(nn.BatchNorm1d(out_channels))
            if index < len(kernels) - 1:
                layers.append(nn.ReLU(inplace=True))
            channels = out_channels
        self.net = nn.Sequential(*layers)
        if in_channels == out_channels:
            self.shortcut = nn.Identity()
        else:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, 1, bias=False),
                nn.BatchNorm1d(out_channels),
            )
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.net(x) + self.shortcut(x))


class ResNet1d(nn.Module):
    """Three residual blocks and a linear map to the five superclasses."""

    def __init__(self, n_leads: int = 8, n_classes: int = 5, channels: tuple[int, ...] = CHANNELS):
        super().__init__()
        blocks: list[ResNetBlock] = []
        in_channels = n_leads
        for out_channels in channels:
            blocks.append(ResNetBlock(in_channels, out_channels))
            in_channels = out_channels
        self.blocks = nn.Sequential(*blocks)
        self.head = nn.Linear(in_channels, n_classes)

    def forward(self, signals: torch.Tensor) -> torch.Tensor:
        hidden = self.blocks(signals)
        return self.head(hidden.mean(dim=-1))
