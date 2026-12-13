"""xCAPT5-Inspired Multi-Scale Motif CNN with Cross-Gated Pooling for PPI.

Inspired by xCAPT5 (Dang & Vu, 2024):
  - Parallel multi-kernel 1D convolutions (k in {3, 7, 15}) extract conserved short
    linear motifs (SLiMs), secondary-structure turns, and domain patches.
  - Channel Squeeze-and-Excitation + Top-K / Max / Mean masked pooling.
  - Symmetric partner-aware cross-gating + lock-and-key bilinear classifier.
"""

from typing import Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import spectral_norm

from models import register_model
from models.base import BasePPIModel
from models.spectral_bilinear import MultiModalityEncoder, SymmetricLockAndKeyBilinear


def _maybe_sn(layer: nn.Module, use_sn: bool) -> nn.Module:
    return spectral_norm(layer) if use_sn else layer


class MultiKernelMotifBlock(nn.Module):
    """Parallel multi-kernel 1D convolutional bank with Squeeze-and-Excitation."""

    def __init__(
        self,
        d_model: int,
        kernels: Sequence[int] = (3, 7, 15),
        dropout: float = 0.2,
        use_sn: bool = True,
    ) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        branch_dim = max(32, d_model // len(kernels))
        self.branches = nn.ModuleList(
            [
                nn.Conv1d(
                    d_model,
                    branch_dim,
                    kernel_size=int(k),
                    padding=int(k) // 2,
                )
                for k in kernels
            ]
        )
        cat_dim = branch_dim * len(kernels)
        self.fuse = _maybe_sn(nn.Linear(cat_dim, d_model), use_sn)
        se_hidden = max(16, d_model // 4)
        self.se = nn.Sequential(
            nn.Linear(d_model, se_hidden),
            nn.GELU(),
            nn.Linear(se_hidden, d_model),
            nn.Sigmoid(),
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # x: [B, L, D], mask: [B, L] bool
        m = mask.unsqueeze(-1).to(x.dtype)
        h = (self.norm(x) * m).transpose(1, 2)  # [B, D, L]
        branch_outs = [F.gelu(conv(h)) for conv in self.branches]
        cat = torch.cat(branch_outs, dim=1).transpose(1, 2)  # [B, L, cat_dim]
        proj = self.drop(F.gelu(self.fuse(cat))) * m

        # Masked Squeeze-and-Excitation
        denom = m.sum(dim=1).clamp(min=1.0)
        sq = proj.sum(dim=1) / denom  # [B, D]
        gate = self.se(sq).unsqueeze(1)  # [B, 1, D]
        return (x + proj * gate) * m


@register_model("multiscale_motif_cnn")
class MultiScaleMotifCNN(BasePPIModel):
    """
    xCAPT5-Inspired Multi-Scale Siamese Motif CNN + Cross-Gated Bilinear PPI Network.

    Strictly order-invariant (`f(A, B) == f(B, A)`) by construction.
    """

    input_type: str = "residue"

    def __init__(
        self,
        embed_dim: int = 1152,
        modality_dims: Optional[Sequence[int]] = None,
        d_model: int = 256,
        kernels: Sequence[int] = (3, 7, 15),
        num_blocks: int = 2,
        topk_pool: int = 4,
        bilinear_rank: int = 128,
        clf_hidden_dim: int = 256,
        dropout: float = 0.25,
        use_spectral_norm: bool = True,
    ) -> None:
        super().__init__()
        self.topk_pool = int(topk_pool)
        self.token_encoder = MultiModalityEncoder(
            embed_dim=embed_dim,
            hidden_dim=d_model,
            modality_dims=modality_dims,
            dropout=dropout,
            use_sn=use_spectral_norm,
        )
        self.blocks = nn.ModuleList(
            [
                MultiKernelMotifBlock(
                    d_model=d_model,
                    kernels=kernels,
                    dropout=dropout,
                    use_sn=use_spectral_norm,
                )
                for _ in range(num_blocks)
            ]
        )
        self.seq_norm = nn.LayerNorm(d_model)

        # Multi-scale sequence summary: [max, topk_mean, mean] -> 3 * d_model
        pooled_dim = d_model * 3
        self.pool_proj = nn.Sequential(
            nn.LayerNorm(pooled_dim),
            _maybe_sn(nn.Linear(pooled_dim, d_model), use_spectral_norm),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        # Symmetric partner cross-gating
        self.partner_gate = nn.Sequential(
            nn.LayerNorm(d_model),
            _maybe_sn(nn.Linear(d_model, d_model), use_spectral_norm),
            nn.Sigmoid(),
        )
        self.interaction = SymmetricLockAndKeyBilinear(
            dim=d_model,
            bilinear_rank=bilinear_rank,
            use_sn=use_spectral_norm,
        )
        self.classifier = nn.Sequential(
            nn.LayerNorm(self.interaction.out_dim),
            _maybe_sn(
                nn.Linear(self.interaction.out_dim, clf_hidden_dim), use_spectral_norm
            ),
            nn.GELU(),
            nn.Dropout(dropout),
            _maybe_sn(nn.Linear(clf_hidden_dim, 1), use_spectral_norm),
        )

    def _encode_and_pool(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        h = self.token_encoder(x) * mask.unsqueeze(-1).to(x.dtype)
        for blk in self.blocks:
            h = blk(h, mask)
        h = self.seq_norm(h)

        h32 = h.float()
        mf = mask.float().unsqueeze(-1)
        mean_p = (h32 * mf).sum(dim=1) / mf.sum(dim=1).clamp(min=1.0)

        neg_inf = -1e4
        h_masked = h32.masked_fill(~mask.unsqueeze(-1), neg_inf)
        max_p = h_masked.amax(dim=1)

        k = min(self.topk_pool, h.shape[1])
        topk_vals = torch.topk(h_masked, k=k, dim=1).values  # [B, k, D]
        topk_valid = (topk_vals > (neg_inf * 0.5)).float()
        topk_p = (topk_vals * topk_valid).sum(dim=1) / topk_valid.sum(dim=1).clamp(min=1.0)

        summary = torch.cat([max_p, topk_p, mean_p], dim=-1).to(x.dtype)
        return self.pool_proj(summary)

    def forward(
        self,
        x_a: torch.Tensor,
        x_b: torch.Tensor,
        mask_a: Optional[torch.Tensor] = None,
        mask_b: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> torch.Tensor:
        bsz, la, _ = x_a.shape
        lb = x_b.shape[1]
        if mask_a is None:
            mask_a = torch.ones((bsz, la), dtype=torch.bool, device=x_a.device)
        if mask_b is None:
            mask_b = torch.ones((bsz, lb), dtype=torch.bool, device=x_b.device)

        v_a = self._encode_and_pool(x_a, mask_a)
        v_b = self._encode_and_pool(x_b, mask_b)

        # Reciprocal partner-aware channel gating (strictly symmetric)
        u_a = F.normalize(v_a * (0.5 + self.partner_gate(v_b)), p=2, dim=-1)
        u_b = F.normalize(v_b * (0.5 + self.partner_gate(v_a)), p=2, dim=-1)

        pair_feat = self.interaction(u_a, u_b)
        return self.classifier(pair_feat).squeeze(-1)
