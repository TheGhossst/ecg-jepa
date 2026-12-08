"""JEPA on a QRS stream and an ST stream that share one time index.

Both convolutions use stride equal to the patch size. The ST kernel is not
allowed to exceed that stride, so a kept token cannot gather samples from a
masked bin. `same` predicts each stream from itself. `cross` predicts the
masked ST stream from the visible QRS stream, and the reverse.
"""

from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F

from ecg_jepa.config import Config
from ecg_jepa.models.jepa import JEPAOutput, Predictor, sample_time_mask
from ecg_jepa.models.transformer import TransformerBlock


class DualStem(nn.Module):
    """Two non-overlapping convolutions. Each bin stays inside its own stride."""

    def __init__(self, n_leads: int, patch_size: int, dim: int, qrs_kernel: int, st_kernel: int):
        super().__init__()
        if not 1 <= qrs_kernel <= patch_size:
            raise ValueError(f"QRS kernel {qrs_kernel} must sit inside the patch of {patch_size}")
        if not 1 <= st_kernel <= patch_size:
            raise ValueError(
                f"ST kernel {st_kernel} must be <= patch {patch_size} so bins do not overlap"
            )
        self.patch_size = patch_size
        self.qrs = nn.Conv1d(n_leads, dim, qrs_kernel, stride=patch_size)
        self.st = nn.Conv1d(n_leads, dim, st_kernel, stride=patch_size)

    def forward(self, signal: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.qrs(signal).transpose(1, 2), self.st(signal).transpose(1, 2)


class DualStreamEncoder(nn.Module):
    """Shared transformer, applied once to each stem."""

    def __init__(self, cfg: Config):
        super().__init__()
        if cfg.enc_dim % cfg.enc_heads != 0:
            raise ValueError(f"dim {cfg.enc_dim} must be divisible by heads {cfg.enc_heads}")
        self.stem = DualStem(
            cfg.n_leads, cfg.patch_size, cfg.enc_dim, cfg.qrs_kernel, cfg.st_kernel
        )
        self.pos_embed = nn.Parameter(torch.zeros(1, cfg.n_patches, cfg.enc_dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        self.blocks = nn.ModuleList(
            TransformerBlock(cfg.enc_dim, cfg.enc_heads, cfg.mlp_ratio) for _ in range(cfg.enc_depth)
        )
        self.norm = nn.LayerNorm(cfg.enc_dim)

    def _run(self, tokens: torch.Tensor, keep_idx: torch.Tensor | None) -> torch.Tensor:
        if keep_idx is not None:
            tokens = tokens.index_select(1, keep_idx)
            positions = self.pos_embed[:, keep_idx]
        else:
            positions = self.pos_embed
        hidden = tokens + positions
        for block in self.blocks:
            hidden = block(hidden)
        return self.norm(hidden)

    def streams(
        self,
        signal: torch.Tensor,
        keep_idx: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        qrs, st = self.stem(signal)
        return self._run(qrs, keep_idx), self._run(st, keep_idx)

    def forward(
        self,
        signal: torch.Tensor,
        keep_idx: torch.Tensor | None = None,
    ) -> torch.Tensor:
        qrs, st = self.streams(signal, keep_idx)
        return torch.cat((qrs, st), dim=-1)


class DualJEPA(nn.Module):
    """Two-stream JEPA. The EMA teacher is a copy of the context encoder."""

    def __init__(self, cfg: Config):
        super().__init__()
        if cfg.stream_coupling not in ("same", "cross"):
            raise ValueError(f"unknown stream_coupling {cfg.stream_coupling}")
        self.n_patches = cfg.n_patches
        self.coupling = cfg.stream_coupling
        self.mask_ratio_min = cfg.mask_ratio_min
        self.mask_ratio_max = cfg.mask_ratio_max
        self.context_encoder = DualStreamEncoder(cfg)
        self.target_encoder = DualStreamEncoder(cfg)
        self.target_encoder.load_state_dict(self.context_encoder.state_dict())
        for parameter in self.target_encoder.parameters():
            parameter.requires_grad = False
        self.predictor = Predictor(
            n_patches=cfg.n_patches,
            enc_dim=cfg.enc_dim,
            pred_dim=cfg.pred_dim,
            depth=cfg.pred_depth,
            heads=cfg.pred_heads,
            mlp_ratio=cfg.mlp_ratio,
        )

    def train(self, mode: bool = True):
        super().train(mode)
        self.target_encoder.eval()
        return self

    def forward(self, signal: torch.Tensor) -> JEPAOutput:
        keep_idx, mask_idx = sample_time_mask(
            self.n_patches,
            self.mask_ratio_min,
            self.mask_ratio_max,
            signal.device,
        )
        context_qrs, context_st = self.context_encoder.streams(signal, keep_idx)
        with torch.no_grad():
            target_qrs, target_st = self.target_encoder.streams(signal, None)
        if self.coupling == "cross":
            qrs_context, st_context = context_st, context_qrs
        else:
            qrs_context, st_context = context_qrs, context_st
        pred_qrs = self.predictor(qrs_context, keep_idx, mask_idx, self.n_patches)
        pred_st = self.predictor(st_context, keep_idx, mask_idx, self.n_patches)
        target_qrs = target_qrs.index_select(1, mask_idx)
        target_st = target_st.index_select(1, mask_idx)
        loss = F.smooth_l1_loss(pred_qrs, target_qrs) + F.smooth_l1_loss(pred_st, target_st)
        embed_std = torch.stack(
            (
                target_qrs.std(dim=0, unbiased=False).mean(),
                target_st.std(dim=0, unbiased=False).mean(),
            )
        ).mean()
        return JEPAOutput(
            loss=loss,
            embed_std=embed_std,
            pred=torch.cat((pred_qrs, pred_st), dim=-1),
            target=torch.cat((target_qrs, target_st), dim=-1),
            keep_idx=keep_idx,
            mask_idx=mask_idx,
        )
