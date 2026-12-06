"""Two supervised conv branches, one at QRS width and one at ST width.

The QRS stack stays inside 80–120 ms. The ST stack stays inside 200–400 ms.
Each branch is pooled with its mean and its max, so one abnormal beat is not
averaged out of a 10 s recording. The four vectors are concatenated into five
logits. This module does not load a JEPA checkpoint.
"""

from __future__ import annotations

import torch
from torch import nn

# At 100 Hz a sample is 10 ms. Kernel lists are (stem, residual, residual).
QRS_KERNELS = (7, 3, 3)
ST_KERNELS = (25, 5, 5)
WIDTH = 128


def receptive_field(kernels: tuple[int, ...]) -> int:
    """Samples seen by the last layer when every stride is 1."""
    return 1 + sum(kernel - 1 for kernel in kernels)


def _check_fields() -> None:
    qrs = receptive_field(QRS_KERNELS)
    st = receptive_field(ST_KERNELS)
    if not 8 <= qrs <= 12:
        raise RuntimeError(f"QRS receptive field {qrs} is outside 8–12 samples")
    if not 20 <= st <= 40:
        raise RuntimeError(f"ST receptive field {st} is outside 20–40 samples")


_check_fields()


class ResidualConv(nn.Module):
    def __init__(self, width: int, kernel: int):
        super().__init__()
        padding = kernel // 2
        self.conv1 = nn.Conv1d(width, width, kernel, padding=padding, bias=False)
        self.norm1 = nn.BatchNorm1d(width)
        self.conv2 = nn.Conv1d(width, width, kernel, padding=padding, bias=False)
        self.norm2 = nn.BatchNorm1d(width)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hidden = self.act(self.norm1(self.conv1(x)))
        hidden = self.norm2(self.conv2(hidden))
        return self.act(x + hidden)


class ConvBranch(nn.Module):
    def __init__(self, n_leads: int, width: int, kernels: tuple[int, ...]):
        super().__init__()
        if len(kernels) != 3 or kernels[1] != kernels[2]:
            raise ValueError("a branch takes a stem kernel and one residual pair")
        stem, block, _second = kernels
        if stem % 2 == 0 or block % 2 == 0:
            raise ValueError("kernels stay odd so same-padding keeps the length")
        self.kernels = kernels
        self.stem = nn.Conv1d(n_leads, width, stem, padding=stem // 2, bias=False)
        self.stem_norm = nn.BatchNorm1d(width)
        self.stem_act = nn.GELU()
        self.block = ResidualConv(width, block)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hidden = self.stem_act(self.stem_norm(self.stem(x)))
        return self.block(hidden)


class DualScaleClassifier(nn.Module):
    """QRS branch and ST branch, mean and max of each, then five logits."""

    def __init__(self, n_leads: int = 8, n_classes: int = 5, width: int = WIDTH):
        super().__init__()
        self.qrs = ConvBranch(n_leads, width, QRS_KERNELS)
        self.st = ConvBranch(n_leads, width, ST_KERNELS)
        self.head = nn.Linear(4 * width, n_classes)

    def forward(self, signals: torch.Tensor) -> torch.Tensor:
        pooled = torch.cat(
            (
                _mean_max(self.qrs(signals)),
                _mean_max(self.st(signals)),
            ),
            dim=-1,
        )
        return self.head(pooled)


def _mean_max(hidden: torch.Tensor) -> torch.Tensor:
    return torch.cat((hidden.mean(dim=-1), hidden.amax(dim=-1)), dim=-1)
