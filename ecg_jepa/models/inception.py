"""InceptionTime for an 8-lead, 10-second ECG.

Six inception modules, a residual every third module, then a mean over time.
Kernels are 39, 19, and 9 samples: about 400 ms, 200 ms, and 100 ms at 100 Hz.
That is the multi-scale stack from Fawaz et al., with odd kernels so same
padding keeps the recording length.
"""

from __future__ import annotations

import torch
from torch import nn

KERNELS = (39, 19, 9)
FILTERS = 32
DEPTH = 6


class InceptionModule(nn.Module):
    def __init__(self, in_channels: int, filters: int, kernels: tuple[int, ...] = KERNELS):
        super().__init__()
        if any(kernel % 2 == 0 for kernel in kernels):
            raise ValueError("inception kernels stay odd so same padding keeps the length")
        self.bottleneck = (
            nn.Conv1d(in_channels, filters, 1, bias=False) if in_channels > 1 else nn.Identity()
        )
        bottle = filters if in_channels > 1 else in_channels
        self.convs = nn.ModuleList(
            nn.Conv1d(bottle, filters, kernel, padding=kernel // 2, bias=False) for kernel in kernels
        )
        self.pool = nn.Sequential(
            nn.MaxPool1d(kernel_size=3, stride=1, padding=1),
            nn.Conv1d(in_channels, filters, 1, bias=False),
        )
        self.norm = nn.BatchNorm1d(filters * (len(kernels) + 1))
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hidden = self.bottleneck(x)
        branches = [conv(hidden) for conv in self.convs]
        branches.append(self.pool(x))
        return self.act(self.norm(torch.cat(branches, dim=1)))


class _Shortcut(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        if in_channels == out_channels:
            self.proj = nn.BatchNorm1d(in_channels)
        else:
            self.proj = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, 1, bias=False),
                nn.BatchNorm1d(out_channels),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)


class InceptionTime(nn.Module):
    """Six inception modules and a linear map to the five superclasses."""

    def __init__(
        self,
        n_leads: int = 8,
        n_classes: int = 5,
        filters: int = FILTERS,
        depth: int = DEPTH,
    ):
        super().__init__()
        if depth % 3 != 0:
            raise ValueError("depth is a multiple of 3 so every residual covers three modules")
        modules: list[InceptionModule] = []
        shortcuts: list[_Shortcut] = []
        channels = n_leads
        out_channels = filters * (len(KERNELS) + 1)
        for index in range(depth):
            modules.append(InceptionModule(channels, filters))
            channels = out_channels
            if index % 3 == 2:
                residual_in = n_leads if index == 2 else out_channels
                shortcuts.append(_Shortcut(residual_in, out_channels))
        self.modules_ = nn.ModuleList(modules)
        self.shortcuts = nn.ModuleList(shortcuts)
        self.act = nn.ReLU(inplace=True)
        self.head = nn.Linear(out_channels, n_classes)

    def forward(self, signals: torch.Tensor) -> torch.Tensor:
        hidden = signals
        residual = signals
        shortcut_index = 0
        for index, module in enumerate(self.modules_):
            hidden = module(hidden)
            if index % 3 == 2:
                residual = self.shortcuts[shortcut_index](residual)
                hidden = self.act(hidden + residual)
                residual = hidden
                shortcut_index += 1
        return self.head(hidden.mean(dim=-1))
