"""JEPA objective for a multi-lead ECG.

Maps onto Kim et al. Section 3 (arXiv:2410.08559), at a much smaller scale:

- context encoder: the student. It sees only visible time patches (Sec 3.2).
- target encoder: the teacher. It sees the full ECG. Its weights are an EMA of
  the student and it gets no gradient (Appendix B).
- predictor: a narrower transformer. Mask tokens carry the hidden times (Sec 3.2).
- loss: smooth L1 between predicted and teacher embeddings at masked times.

The mask is a set of time indices shared by the batch. Random mode hides
60–70% of times independently. Multiblock mode hides four spans, each about
17.5–22.5% of the recording, and lets those spans overlap. In temporal mode
one token already contains every lead. In per_lead mode each lead is patched
on its own and masked times are dropped before the leads are mixed. CroPA is
not here.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
import torch.nn.functional as F

from ecg_jepa.config import Config
from ecg_jepa.models.transformer import Encoder, TransformerBlock


@dataclass
class JEPAOutput:
    loss: torch.Tensor
    embed_std: torch.Tensor
    pred: torch.Tensor
    target: torch.Tensor
    keep_idx: torch.Tensor
    mask_idx: torch.Tensor
    # Halo only. plain_l1 is the center match. hinge is the excess over the
    # neighbor interpolant. Both are detached.
    plain_l1: torch.Tensor | None = None
    hinge: torch.Tensor | None = None
    center_idx: torch.Tensor | None = None


class Predictor(nn.Module):
    """Predict target-encoder embeddings at the masked times.

    Context embeddings are projected into the predictor width. A single learned
    mask token, plus a 1D position embedding, fills each masked index. Predictor
    positions are also added to the context tokens so both streams share one
    time axis after the projection.
    """

    def __init__(
        self,
        n_patches: int,
        enc_dim: int,
        pred_dim: int,
        depth: int,
        heads: int,
        mlp_ratio: float,
    ):
        super().__init__()
        if pred_dim % heads != 0:
            raise ValueError(f"pred_dim {pred_dim} must be divisible by heads {heads}")
        self.proj = nn.Linear(enc_dim, pred_dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, pred_dim))
        nn.init.trunc_normal_(self.mask_token, std=0.02)
        self.pos_embed = nn.Parameter(torch.zeros(1, n_patches, pred_dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        self.blocks = nn.ModuleList(
            TransformerBlock(pred_dim, heads, mlp_ratio) for _ in range(depth)
        )
        self.norm = nn.LayerNorm(pred_dim)
        self.head = nn.Linear(pred_dim, enc_dim)

    def forward(
        self,
        context: torch.Tensor,
        keep_idx: torch.Tensor,
        mask_idx: torch.Tensor,
        n_patches: int,
    ) -> torch.Tensor:
        batch = context.shape[0]
        ctx = self.proj(context) + self.pos_embed[:, keep_idx]
        mask = self.mask_token.expand(batch, mask_idx.numel(), -1)
        mask = mask + self.pos_embed[:, mask_idx]
        dim = ctx.shape[-1]
        seq = ctx.new_zeros(batch, n_patches, dim)
        seq = seq.scatter(1, keep_idx.view(1, -1, 1).expand(batch, -1, dim), ctx)
        seq = seq.scatter(1, mask_idx.view(1, -1, 1).expand(batch, -1, dim), mask)
        for block in self.blocks:
            seq = block(seq)
        pred = self.head(self.norm(seq))
        return pred.index_select(1, mask_idx)


def block_length_bounds(n_patches: int, ratio_min: float, ratio_max: float) -> tuple[int, int]:
    """Inclusive span length for one multi-block mask, leaving one time visible."""
    low = max(1, int(round(ratio_min * n_patches)))
    high = max(low, int(round(ratio_max * n_patches)))
    high = min(high, n_patches - 1)
    low = min(low, high)
    return low, high


def sample_multiblock_mask(
    n_patches: int,
    n_blocks: int,
    ratio_min: float,
    ratio_max: float,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Union of `n_blocks` contiguous spans, shared by the whole batch.

    Spans may overlap. Overlap merges them into a longer run, which is the
    multi-block target used by Kim et al.: four blocks at ratio (0.175, 0.225).
    """
    low, high = block_length_bounds(n_patches, ratio_min, ratio_max)
    masked = torch.zeros(n_patches, dtype=torch.bool, device=device)
    for _ in range(n_blocks):
        length = int(torch.randint(low, high + 1, (), device=device).item())
        start = int(torch.randint(0, n_patches - length + 1, (), device=device).item())
        masked[start : start + length] = True
    if not bool(masked.any()):
        masked[0] = True
    if bool(masked.all()):
        masked[int(torch.randint(0, n_patches, (), device=device).item())] = False
    index = torch.arange(n_patches, device=device)
    return index[~masked], index[masked]


def sample_halo_mask(
    n_patches: int,
    ratio_min: float,
    ratio_max: float,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Non-overlapping 3-token holes. Returns keep, hole, and centers.

    A center is used only when both neighbors exist. Those three indices go
    in the hole and nowhere else. Keep is whatever remains, and it is never
    empty. The predictor sees the hole. The loss is applied at the centers.
    """
    if n_patches < 3:
        raise ValueError(f"halo mask needs at least 3 tokens, got {n_patches}")
    ratio = torch.empty((), device=device).uniform_(ratio_min, ratio_max).item()
    n_mask = int(round(ratio * n_patches))
    n_mask = min(max(n_mask, 1), n_patches - 1)
    hole = torch.zeros(n_patches, dtype=torch.bool, device=device)
    order = torch.randperm(n_patches - 2, device=device) + 1
    chosen: list[int] = []
    for center in order.tolist():
        if bool(hole[center - 1] or hole[center] or hole[center + 1]):
            continue
        if n_patches - int(hole.sum()) - 3 < 1:
            continue
        hole[center - 1 : center + 2] = True
        chosen.append(int(center))
        if int(hole.sum()) >= n_mask:
            break
    if not chosen:
        raise RuntimeError(f"halo mask could not leave a visible token in {n_patches} patches")
    centers = torch.tensor(sorted(chosen), dtype=torch.long, device=device)
    index = torch.arange(n_patches, device=device)
    return index[~hole], index[hole], centers


def zero_patch_samples(signal: torch.Tensor, centers: torch.Tensor, patch_size: int) -> torch.Tensor:
    """Copy `signal` with each center token's samples set to zero.

    Patches do not overlap, so a neighbor token keeps its own samples. The
    teacher that builds the interpolant then cannot read the center through
    attention, because that token's content is gone.
    """
    blinded = signal.clone()
    if centers.numel() == 0:
        return blinded
    span = torch.zeros(signal.shape[-1], dtype=torch.bool, device=signal.device)
    for center in centers.tolist():
        start = int(center) * patch_size
        span[start : start + patch_size] = True
    blinded[..., span] = 0
    return blinded


def sample_time_mask(
    n_patches: int,
    ratio_min: float,
    ratio_max: float,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """One mask for the whole batch, so every sample has the same shape."""
    ratio = torch.empty((), device=device).uniform_(ratio_min, ratio_max).item()
    n_mask = int(round(ratio * n_patches))
    n_mask = min(max(n_mask, 1), n_patches - 1)
    perm = torch.randperm(n_patches, device=device)
    mask_idx = perm[:n_mask].sort().values
    keep_idx = perm[n_mask:].sort().values
    return keep_idx, mask_idx


@torch.no_grad()
def ema_update(target: nn.Module, online: nn.Module, momentum: float) -> None:
    """target <- momentum * target + (1 - momentum) * online."""
    for p_t, p_o in zip(target.parameters(), online.parameters()):
        p_t.data.mul_(momentum).add_(p_o.data, alpha=1.0 - momentum)


def hinge_is_idle(hinge: float, plain_l1: float, ratio: float = 0.95) -> bool:
    """True when the neighbor fill is not a harder target than the teacher match.

    A hinge that sits on top of the plain loss means the interpolant error is
    about zero, so training is only the hole mask.
    """
    if plain_l1 <= 1e-8:
        return True
    return hinge >= ratio * plain_l1


def ema_momentum(step: int, total_steps: int, ema_start: float, ema_end: float) -> float:
    """Linear ramp used by Kim et al. Appendix B. `step` is the iteration index."""
    if total_steps <= 0:
        return ema_end
    return ema_start + step * (ema_end - ema_start) / total_steps


class JEPA(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.n_patches = cfg.n_patches
        self.mask_mode = cfg.mask_mode
        self.mask_ratio_min = cfg.mask_ratio_min
        self.mask_ratio_max = cfg.mask_ratio_max
        self.multiblock_count = cfg.multiblock_count
        self.multiblock_ratio_min = cfg.multiblock_ratio_min
        self.multiblock_ratio_max = cfg.multiblock_ratio_max
        if self.mask_mode not in ("random", "multiblock", "halo"):
            raise ValueError(f"unknown mask_mode {self.mask_mode}")
        if self.mask_mode == "halo" and cfg.token_mode != "temporal":
            raise ValueError("halo mask is defined on the temporal token grid")
        self.patch_size = cfg.patch_size
        encoder_kwargs = dict(
            n_leads=cfg.n_leads,
            n_patches=cfg.n_patches,
            patch_size=cfg.patch_size,
            dim=cfg.enc_dim,
            depth=cfg.enc_depth,
            heads=cfg.enc_heads,
            mlp_ratio=cfg.mlp_ratio,
            token_mode=cfg.token_mode,
            lead_dim=cfg.lead_dim,
        )
        self.context_encoder = Encoder(**encoder_kwargs)
        self.target_encoder = Encoder(**encoder_kwargs)
        self.target_encoder.load_state_dict(self.context_encoder.state_dict())
        for param in self.target_encoder.parameters():
            param.requires_grad = False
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
        # The teacher is an EMA copy and should not use dropout if it is added later.
        self.target_encoder.eval()
        return self

    def _halo_loss(
        self,
        signal: torch.Tensor,
        keep_idx: torch.Tensor,
        hole_idx: torch.Tensor,
        centers: torch.Tensor,
    ) -> JEPAOutput:
        context = self.context_encoder(signal, keep_idx)
        with torch.no_grad():
            target_tokens = self.target_encoder(signal)
            blinded = zero_patch_samples(signal, centers, self.patch_size)
            blind_tokens = self.target_encoder(blinded)
        pred_hole = self.predictor(context, keep_idx, hole_idx, self.n_patches)
        slots = torch.searchsorted(hole_idx, centers)
        pred = pred_hole.index_select(1, slots)
        target = target_tokens.index_select(1, centers)
        left = blind_tokens.index_select(1, centers - 1)
        right = blind_tokens.index_select(1, centers + 1)
        interpolant = 0.5 * (left + right)
        error = F.smooth_l1_loss(pred, target, reduction="none").mean(dim=-1)
        baseline = F.smooth_l1_loss(interpolant, target, reduction="none").mean(dim=-1)
        hinge = F.relu(error - baseline)
        return JEPAOutput(
            loss=hinge.mean(),
            embed_std=target_tokens.std(dim=0, unbiased=False).mean(),
            pred=pred,
            target=target,
            keep_idx=keep_idx,
            mask_idx=hole_idx,
            plain_l1=error.mean().detach(),
            hinge=hinge.mean().detach(),
            center_idx=centers,
        )

    def forward(self, x: torch.Tensor) -> JEPAOutput:
        if self.mask_mode == "multiblock":
            keep_idx, mask_idx = sample_multiblock_mask(
                self.n_patches,
                self.multiblock_count,
                self.multiblock_ratio_min,
                self.multiblock_ratio_max,
                x.device,
            )
            centers = None
        elif self.mask_mode == "halo":
            keep_idx, mask_idx, centers = sample_halo_mask(
                self.n_patches,
                self.mask_ratio_min,
                self.mask_ratio_max,
                x.device,
            )
            return self._halo_loss(x, keep_idx, mask_idx, centers)
        else:
            keep_idx, mask_idx = sample_time_mask(
                self.n_patches,
                self.mask_ratio_min,
                self.mask_ratio_max,
                x.device,
            )
            centers = None
        context = self.context_encoder(x, keep_idx)
        with torch.no_grad():
            target_tokens = self.target_encoder(x)
        pred = self.predictor(context, keep_idx, mask_idx, self.n_patches)
        target = target_tokens.index_select(1, mask_idx)
        # Guess, not used: several I-JEPA codebases LayerNorm the target
        # embeddings before the loss. Turn this on only if embed_std collapses.
        # target = F.layer_norm(target, (target.shape[-1],))
        loss = F.smooth_l1_loss(pred, target)
        embed_std = target_tokens.std(dim=0, unbiased=False).mean()
        return JEPAOutput(
            loss=loss,
            embed_std=embed_std,
            pred=pred,
            target=target,
            keep_idx=keep_idx,
            mask_idx=mask_idx,
            center_idx=centers,
        )
