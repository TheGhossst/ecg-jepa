"""One learned query per diagnostic superclass.

Each query softmaxes over time and keeps its own pooled vector and its own
logit. The five diagnoses do not share a mean over the recording.
"""

from __future__ import annotations

import torch
from torch import nn


class ClassQueries(nn.Module):
    """Scaled dot-product attention from `n_classes` queries into `(B, T, D)` tokens."""

    def __init__(self, dim: int, n_classes: int = 5):
        super().__init__()
        if n_classes > dim:
            raise ValueError(f"orthogonal queries need dim {dim} >= n_classes {n_classes}")
        self.dim = dim
        self.n_classes = n_classes
        self.query = nn.Parameter(torch.empty(n_classes, dim))
        self.weight = nn.Parameter(torch.empty(n_classes, dim))
        self.bias = nn.Parameter(torch.zeros(n_classes))
        nn.init.orthogonal_(self.query)
        nn.init.xavier_uniform_(self.weight)

    def attention(self, tokens: torch.Tensor) -> torch.Tensor:
        """Softmax weights, shaped `(batch, classes, time)`."""
        scale = tokens.shape[-1] ** 0.5
        scores = torch.einsum("cd,btd->bct", self.query, tokens) / scale
        return torch.softmax(scores, dim=-1)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        weights = self.attention(tokens)
        pooled = torch.einsum("bct,btd->bcd", weights, tokens)
        return (pooled * self.weight).sum(dim=-1) + self.bias
