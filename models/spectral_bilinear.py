"""Multi-PLM Spectral-Normalized Lock-and-Key Bilinear PPI architecture."""

from typing import List, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import spectral_norm

from models import register_model
from models.base import BasePPIModel


def _maybe_sn(layer: nn.Module, use_sn: bool) -> nn.Module:
    return spectral_norm(layer) if use_sn else layer


class SpectralResidualBlock(nn.Module):
    """Pre-LayerNorm residual MLP block with optional spectral normalization."""

    def __init__(self, dim: int, dropout: float = 0.2, use_sn: bool = True) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc1 = _maybe_sn(nn.Linear(dim, dim), use_sn)
        self.fc2 = _maybe_sn(nn.Linear(dim, dim), use_sn)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        h = self.drop(F.gelu(self.fc1(h)))
        h = self.drop(self.fc2(h))
        return x + h


class MultiModalityEncoder(nn.Module):
    """
    Per-modality LayerNorm + gated projection fusion into a shared latent space.

    Handles both single-backbone `[B, D]` and concatenated multi-PLM `[B, sum(modality_dims)]`
    inputs transparently.
    """

    def __init__(
        self,
        embed_dim: int,
        hidden_dim: int,
        modality_dims: Optional[Sequence[int]] = None,
        dropout: float = 0.2,
        use_sn: bool = True,
    ) -> None:
        super().__init__()
        if modality_dims is None or len(modality_dims) == 0:
            self.modality_dims: List[int] = [int(embed_dim)]
        else:
            self.modality_dims = [int(d) for d in modality_dims]
            if sum(self.modality_dims) != int(embed_dim):
                raise ValueError(
                    f"Sum of modality_dims ({sum(self.modality_dims)}) must equal "
                    f"embed_dim ({embed_dim})."
                )

        self.norms = nn.ModuleList([nn.LayerNorm(d) for d in self.modality_dims])
        self.projs = nn.ModuleList(
            [_maybe_sn(nn.Linear(d, hidden_dim), use_sn) for d in self.modality_dims]
        )
        self.gates = nn.ModuleList(
            [nn.Linear(d, 1) for d in self.modality_dims]
        ) if len(self.modality_dims) > 1 else None
        self.out_norm = nn.LayerNorm(hidden_dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if len(self.modality_dims) == 1:
            h = self.projs[0](self.norms[0](x))
            return self.out_norm(self.drop(F.gelu(h)))

        chunks = torch.split(x, self.modality_dims, dim=-1)
        projected = []
        gate_logits = []
        assert self.gates is not None
        for chunk, norm, proj, gate in zip(chunks, self.norms, self.projs, self.gates):
            c_norm = norm(chunk)
            projected.append(F.gelu(proj(c_norm)))
            gate_logits.append(gate(c_norm))

        weights = F.softmax(torch.cat(gate_logits, dim=-1), dim=-1)  # [..., M]
        stacked = torch.stack(projected, dim=-2)  # [..., M, H]
        fused = (stacked * weights.unsqueeze(-1)).sum(dim=-2)
        return self.out_norm(self.drop(fused))


class SymmetricLockAndKeyBilinear(nn.Module):
    """
    Order-invariant lock-and-key interaction module.

    Combines similarity features `(u_a * u_b, |u_a - u_b|, cos(u_a, u_b))` with a
    symmetrized asymmetric low-rank bilinear term:
        `0.5 * ((P1 u_a) * (P2 u_b) + (P1 u_b) * (P2 u_a))`
    which captures complementary (non-identical) binding interfaces while remaining
    strictly invariant to `(A, B) <-> (B, A)` swaps.
    """

    def __init__(
        self,
        dim: int,
        bilinear_rank: int = 128,
        use_sn: bool = True,
    ) -> None:
        super().__init__()
        self.p1 = _maybe_sn(nn.Linear(dim, bilinear_rank, bias=False), use_sn)
        self.p2 = _maybe_sn(nn.Linear(dim, bilinear_rank, bias=False), use_sn)
        self.out_dim = dim * 2 + bilinear_rank + 1

    def forward(self, u_a: torch.Tensor, u_b: torch.Tensor) -> torch.Tensor:
        hadamard = u_a * u_b
        abs_diff = torch.abs(u_a - u_b)
        cos_sim = F.cosine_similarity(u_a, u_b, dim=-1).unsqueeze(-1)
        lock_key = 0.5 * (
            self.p1(u_a) * self.p2(u_b) + self.p1(u_b) * self.p2(u_a)
        )
        return torch.cat([hadamard, abs_diff, lock_key, cos_sim], dim=-1)


@register_model("multi_plm_spectral_bilinear")
class MultiPLMSpectralBilinear(BasePPIModel):
    """
    Multi-PLM Gated Fusion + Spectral-Normalized Siamese Encoder + Lock-and-Key Bilinear Head.

    Designed for strong cross-species OOD generalization via bi-Lipschitz spectral
    normalization, multi-backbone/multi-stat fusion, and strictly order-invariant
    complementary bilinear geometry.
    """

    input_type: str = "pooled"

    def __init__(
        self,
        embed_dim: int = 1280,
        modality_dims: Optional[Sequence[int]] = None,
        hidden_dim: int = 512,
        num_res_blocks: int = 2,
        bilinear_rank: int = 128,
        clf_hidden_dim: int = 256,
        dropout: float = 0.25,
        use_spectral_norm: bool = True,
        normalize_latent: bool = True,
    ) -> None:
        super().__init__()
        self.normalize_latent = bool(normalize_latent)
        self.input_encoder = MultiModalityEncoder(
            embed_dim=embed_dim,
            hidden_dim=hidden_dim,
            modality_dims=modality_dims,
            dropout=dropout,
            use_sn=use_spectral_norm,
        )
        self.res_blocks = nn.ModuleList(
            [
                SpectralResidualBlock(
                    hidden_dim, dropout=dropout, use_sn=use_spectral_norm
                )
                for _ in range(num_res_blocks)
            ]
        )
        self.latent_norm = nn.LayerNorm(hidden_dim)
        self.interaction = SymmetricLockAndKeyBilinear(
            dim=hidden_dim,
            bilinear_rank=bilinear_rank,
            use_sn=use_spectral_norm,
        )
        self.classifier = nn.Sequential(
            nn.LayerNorm(self.interaction.out_dim),
            _maybe_sn(nn.Linear(self.interaction.out_dim, clf_hidden_dim), use_spectral_norm),
            nn.GELU(),
            nn.Dropout(dropout),
            _maybe_sn(nn.Linear(clf_hidden_dim, 1), use_spectral_norm),
        )

    def encode_protein(self, x: torch.Tensor) -> torch.Tensor:
        h = self.input_encoder(x)
        for blk in self.res_blocks:
            h = blk(h)
        h = self.latent_norm(h)
        if self.normalize_latent:
            h = F.normalize(h, p=2, dim=-1)
        return h

    def forward(self, x_a: torch.Tensor, x_b: torch.Tensor, **kwargs) -> torch.Tensor:
        u_a = self.encode_protein(x_a)
        u_b = self.encode_protein(x_b)
        pair_feat = self.interaction(u_a, u_b)
        return self.classifier(pair_feat).squeeze(-1)
