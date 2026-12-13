"""Residue/Segment-Level Bilinear Attention & Implicit Contact-Map PPI architecture.

Inspired by PPI-BAN (2025), D-SCRIPT, and Handshake (2026):
  - Encodes variable-length / segment-pooled token sequences `[B, L, D]` with masked
    depthwise-separable local 1D convolutions.
  - Computes a strictly symmetric multi-head residue/segment affinity tensor
    `M in R^{B x H x La x Lb}` via normalized lock-and-key bilinear scoring.
  - Refines local binding patches with a transpose-symmetrized 2D residual CNN.
  - Pools sparse top-k / log-sum-exp binding hotspots + bilinear-attended context
    (avoiding whole-protein mean-pooling shortcuts), regularized by contact L1 sparsity.
"""

import math
from typing import Dict, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import spectral_norm

from models import register_model
from models.base import BasePPIModel
from models.spectral_bilinear import MultiModalityEncoder


def _maybe_sn(layer: nn.Module, use_sn: bool) -> nn.Module:
    return spectral_norm(layer) if use_sn else layer


class MaskedDepthwiseSeparableBlock(nn.Module):
    """Masked 1D depthwise-separable residual convolution block for local motif context."""

    def __init__(
        self, dim: int, kernel_size: int = 3, dropout: float = 0.2, use_sn: bool = True
    ) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.dw = nn.Conv1d(
            dim, dim, kernel_size=kernel_size, padding=kernel_size // 2, groups=dim
        )
        self.pw = _maybe_sn(nn.Linear(dim, dim), use_sn)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # x: [B, L, D], mask: [B, L] bool
        m = mask.unsqueeze(-1).to(x.dtype)
        h = self.norm(x) * m
        h = self.dw(h.transpose(1, 2)).transpose(1, 2)
        h = F.gelu(h)
        h = self.drop(self.pw(h))
        return (x + h) * m


class Symmetric2DPatchRefiner(nn.Module):
    """2D residual CNN over `[B, H, La, Lb]` explicitly symmetrized under transpose."""

    def __init__(self, channels: int, dropout: float = 0.15) -> None:
        super().__init__()
        groups = min(4, channels) if channels % min(4, channels) == 0 else 1
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.norm1 = nn.GroupNorm(groups, channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.norm2 = nn.GroupNorm(groups, channels)
        self.drop = nn.Dropout2d(dropout)

    def _apply_conv(self, m: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.norm1(self.conv1(m)))
        h = self.drop(h)
        h = self.norm2(self.conv2(h))
        return h

    def forward(self, m: torch.Tensor, pair_mask: torch.Tensor) -> torch.Tensor:
        # Enforce exact transpose symmetry: f(M^T) == f(M)^T
        m_masked = m * pair_mask
        h_fwd = self._apply_conv(m_masked)
        h_rev = self._apply_conv(m_masked.transpose(-1, -2)).transpose(-1, -2)
        return (m_masked + 0.5 * (h_fwd + h_rev)) * pair_mask


@register_model("residue_ban_contact")
class ResidueBANContactNet(BasePPIModel):
    """
    Residue/Segment-Level Bilinear Attention & Implicit Contact-Map PPI Network.

    Strictly order-invariant (`f(A, B) == f(B, A)`) by construction.
    """

    input_type: str = "residue"

    def __init__(
        self,
        embed_dim: int = 1152,
        modality_dims: Optional[Sequence[int]] = None,
        d_model: int = 256,
        num_heads: int = 4,
        head_dim: int = 64,
        topk_patches: int = 8,
        topk_chain: int = 4,
        clf_hidden_dim: int = 256,
        dropout: float = 0.25,
        use_spectral_norm: bool = True,
        sparsity_weight: float = 0.01,
    ) -> None:
        super().__init__()
        self.num_heads = int(num_heads)
        self.head_dim = int(head_dim)
        self.topk_patches = int(topk_patches)
        self.topk_chain = int(topk_chain)
        self.sparsity_weight = float(sparsity_weight)

        self.token_encoder = MultiModalityEncoder(
            embed_dim=embed_dim,
            hidden_dim=d_model,
            modality_dims=modality_dims,
            dropout=dropout,
            use_sn=use_spectral_norm,
        )
        self.local_blocks = nn.ModuleList(
            [
                MaskedDepthwiseSeparableBlock(
                    d_model, kernel_size=3, dropout=dropout, use_sn=use_spectral_norm
                ),
                MaskedDepthwiseSeparableBlock(
                    d_model, kernel_size=5, dropout=dropout, use_sn=use_spectral_norm
                ),
            ]
        )
        self.seq_norm = nn.LayerNorm(d_model)

        proj_dim = self.num_heads * self.head_dim
        self.q_proj = _maybe_sn(nn.Linear(d_model, proj_dim, bias=False), use_spectral_norm)
        self.k_proj = _maybe_sn(nn.Linear(d_model, proj_dim, bias=False), use_spectral_norm)
        self.log_scale = nn.Parameter(torch.full((1, self.num_heads, 1, 1), math.log(4.0)))

        self.patch_refiner = Symmetric2DPatchRefiner(self.num_heads, dropout=dropout * 0.5)

        # Per-head sparse patch stats (4 per head: max, topk_patch, lse, chain_topk)
        # + bilinear-attended context summary ([c_a * c_b, |c_a - c_b|, cos])
        feat_dim = self.num_heads * 4 + d_model * 2 + 1
        self.classifier = nn.Sequential(
            nn.LayerNorm(feat_dim),
            _maybe_sn(nn.Linear(feat_dim, clf_hidden_dim), use_spectral_norm),
            nn.GELU(),
            nn.Dropout(dropout),
            _maybe_sn(nn.Linear(clf_hidden_dim, 1), use_spectral_norm),
        )

    def _encode_chain(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        h = self.token_encoder(x) * mask.unsqueeze(-1).to(x.dtype)
        for blk in self.local_blocks:
            h = blk(h, mask)
        return self.seq_norm(h) * mask.unsqueeze(-1).to(x.dtype)

    def forward_with_aux(
        self,
        x_a: torch.Tensor,
        x_b: torch.Tensor,
        mask_a: Optional[torch.Tensor] = None,
        mask_b: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> Dict[str, torch.Tensor]:
        bsz, la, _ = x_a.shape
        lb = x_b.shape[1]
        if mask_a is None:
            mask_a = torch.ones((bsz, la), dtype=torch.bool, device=x_a.device)
        if mask_b is None:
            mask_b = torch.ones((bsz, lb), dtype=torch.bool, device=x_b.device)

        h_a = self._encode_chain(x_a, mask_a)  # [B, La, d_model]
        h_b = self._encode_chain(x_b, mask_b)  # [B, Lb, d_model]

        # Multi-head normalized lock-and-key bilinear affinity map [B, H, La, Lb]
        qa = F.normalize(
            self.q_proj(h_a).view(bsz, la, self.num_heads, self.head_dim).transpose(1, 2),
            p=2,
            dim=-1,
        )
        ka = F.normalize(
            self.k_proj(h_a).view(bsz, la, self.num_heads, self.head_dim).transpose(1, 2),
            p=2,
            dim=-1,
        )
        qb = F.normalize(
            self.q_proj(h_b).view(bsz, lb, self.num_heads, self.head_dim).transpose(1, 2),
            p=2,
            dim=-1,
        )
        kb = F.normalize(
            self.k_proj(h_b).view(bsz, lb, self.num_heads, self.head_dim).transpose(1, 2),
            p=2,
            dim=-1,
        )

        scale = self.log_scale.exp().clamp(0.5, 20.0)
        sim_ab = torch.matmul(qa, kb.transpose(-1, -2))
        sim_ba_t = torch.matmul(ka, qb.transpose(-1, -2))
        m_raw = 0.5 * (sim_ab + sim_ba_t) * scale  # [B, H, La, Lb]

        pair_mask_bool = mask_a[:, None, :, None] & mask_b[:, None, None, :]
        pair_mask = pair_mask_bool.to(m_raw.dtype)

        m_refined = self.patch_refiner(m_raw, pair_mask)  # [B, H, La, Lb]

        # Perform masking & sparse pooling in float32 for numerical safety under bf16/fp16
        m32 = m_refined.float()
        neg_inf = -1e4
        m_masked = m32.masked_fill(~pair_mask_bool, neg_inf)

        # 1. Global max hotspot per head
        flat = m_masked.view(bsz, self.num_heads, la * lb)
        max_pool = flat.amax(dim=-1)  # [B, H]

        # 2. Top-K patch mean per head (handles small valid counts safely)
        k_patch = min(self.topk_patches, la * lb)
        topk_vals = torch.topk(flat, k=k_patch, dim=-1).values
        topk_valid = (topk_vals > (neg_inf * 0.5)).float()
        topk_patch = (topk_vals * topk_valid).sum(dim=-1) / topk_valid.sum(dim=-1).clamp(min=1.0)

        # 3. Smooth log-sum-exp patch energy (subtract log(valid_count) for length invariance)
        valid_counts = pair_mask_bool.float().sum(dim=(-1, -2)).clamp(min=1.0)  # [B, 1]
        lse_pool = torch.logsumexp(flat, dim=-1) - torch.log(valid_counts)

        # 4. Symmetric chain-level interface coverage (row-max top-k & col-max top-k)
        row_max = m_masked.amax(dim=-1)  # [B, H, La]
        col_max = m_masked.amax(dim=-2)  # [B, H, Lb]
        ka_top = min(self.topk_chain, la)
        kb_top = min(self.topk_chain, lb)
        rm_top = torch.topk(row_max, k=ka_top, dim=-1).values
        cm_top = torch.topk(col_max, k=kb_top, dim=-1).values
        rm_val = (rm_top > (neg_inf * 0.5)).float()
        cm_val = (cm_top > (neg_inf * 0.5)).float()
        row_pool = (rm_top * rm_val).sum(dim=-1) / rm_val.sum(dim=-1).clamp(min=1.0)
        col_pool = (cm_top * cm_val).sum(dim=-1) / cm_val.sum(dim=-1).clamp(min=1.0)
        chain_pool = 0.5 * (row_pool + col_pool)

        patch_feats = torch.cat([max_pool, topk_patch, lse_pool, chain_pool], dim=-1)

        # 5. Bilinear-attention-weighted residue context summary (symmetric)
        attn_map = m_masked.mean(dim=1)  # [B, La, Lb]
        w_a = F.softmax(attn_map.amax(dim=-1), dim=-1)  # [B, La]
        w_b = F.softmax(attn_map.amax(dim=-2), dim=-1)  # [B, Lb]
        c_a = torch.bmm(w_a.unsqueeze(1), h_a.float()).squeeze(1)  # [B, d_model]
        c_b = torch.bmm(w_b.unsqueeze(1), h_b.float()).squeeze(1)  # [B, d_model]
        cos_c = F.cosine_similarity(c_a, c_b, dim=-1).unsqueeze(-1)

        pair_feat = torch.cat(
            [patch_feats, c_a * c_b, torch.abs(c_a - c_b), cos_c], dim=-1
        ).to(x_a.dtype)
        logits = self.classifier(pair_feat).squeeze(-1)

        aux_loss = None
        if self.training and self.sparsity_weight > 0.0:
            # Encourage localized sparse contact maps over valid entries
            contact_probs = torch.sigmoid(m32) * pair_mask_bool.float()
            mean_density = contact_probs.sum() / (
                pair_mask_bool.float().sum().clamp(min=1.0) * self.num_heads
            )
            aux_loss = self.sparsity_weight * mean_density

        return {
            "logits": logits,
            "aux_loss": aux_loss,
            "contact_map": m32.mean(dim=1),
        }

    def forward(
        self,
        x_a: torch.Tensor,
        x_b: torch.Tensor,
        mask_a: Optional[torch.Tensor] = None,
        mask_b: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> torch.Tensor:
        return self.forward_with_aux(x_a, x_b, mask_a=mask_a, mask_b=mask_b, **kwargs)["logits"]
