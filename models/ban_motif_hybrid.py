"""Hybrid Multi-Scale Motif + Symmetric Contact-Patch BAN PPI Architecture.

Combines the two complementary Phase 2 winners into one strictly symmetric model:
  - From `multiscale_motif_cnn` (lowest hub shortcutting, best Rice AUROC/F1):
      Parallel multi-kernel 1D convolutions (k in {3, 7, 15}) + masked Squeeze-and-Excitation
      and reciprocal partner-aware channel cross-gating.
  - From `residue_ban_contact` (SOTA AUPRC across DeepAraPPI & ESMAraPPI C2/C3/Rice):
      Normalized multi-head lock-and-key bilinear affinity tensor `M in R^{B x H x La x Lb}`,
      transpose-symmetrized 2D residual CNN binding-patch refiner, sparse patch pooling
      (max, top-k, length-normalized LSE, chain coverage), and L1 contact sparsity.
"""

import math
from typing import Dict, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import spectral_norm

from models import register_model
from models.base import BasePPIModel
from models.multiscale_motif_cnn import MultiKernelMotifBlock
from models.residue_ban_contact import Symmetric2DPatchRefiner
from models.spectral_bilinear import MultiModalityEncoder, SymmetricLockAndKeyBilinear


def _maybe_sn(layer: nn.Module, use_sn: bool) -> nn.Module:
    return spectral_norm(layer) if use_sn else layer


@register_model("ban_motif_hybrid")
class BANMotifHybridNet(BasePPIModel):
    """
    Multi-Scale Motif Contact-Map BAN + Cross-Gated Lock-and-Key Bilinear Network.

    Strictly order-invariant (`f(A, B) == f(B, A)`) and padding-invariant by construction.
    """

    input_type: str = "residue"

    def __init__(
        self,
        embed_dim: int = 3456,
        modality_dims: Optional[Sequence[int]] = None,
        d_model: int = 256,
        kernels: Sequence[int] = (3, 7, 15),
        num_motif_blocks: int = 2,
        num_heads: int = 4,
        head_dim: int = 64,
        topk_patches: int = 8,
        topk_chain: int = 4,
        bilinear_rank: int = 128,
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
        self.motif_blocks = nn.ModuleList(
            [
                MultiKernelMotifBlock(
                    d_model=d_model,
                    kernels=kernels,
                    dropout=dropout,
                    use_sn=use_spectral_norm,
                )
                for _ in range(num_motif_blocks)
            ]
        )
        self.seq_norm = nn.LayerNorm(d_model)

        proj_dim = self.num_heads * self.head_dim
        self.q_proj = _maybe_sn(nn.Linear(d_model, proj_dim, bias=False), use_spectral_norm)
        self.k_proj = _maybe_sn(nn.Linear(d_model, proj_dim, bias=False), use_spectral_norm)
        self.log_scale = nn.Parameter(torch.full((1, self.num_heads, 1, 1), math.log(4.0)))

        self.patch_refiner = Symmetric2DPatchRefiner(self.num_heads, dropout=dropout * 0.5)

        # Reciprocal partner-aware channel gating on contact-attended interface context
        self.partner_gate = nn.Sequential(
            nn.LayerNorm(d_model),
            _maybe_sn(nn.Linear(d_model, d_model), use_spectral_norm),
            nn.Sigmoid(),
        )
        self.context_interaction = SymmetricLockAndKeyBilinear(
            dim=d_model,
            bilinear_rank=bilinear_rank,
            use_sn=use_spectral_norm,
        )

        # 4 sparse contact-patch stats per head + cross-gated bilinear context
        feat_dim = self.num_heads * 4 + self.context_interaction.out_dim
        self.classifier = nn.Sequential(
            nn.LayerNorm(feat_dim),
            _maybe_sn(nn.Linear(feat_dim, clf_hidden_dim), use_spectral_norm),
            nn.GELU(),
            nn.Dropout(dropout),
            _maybe_sn(nn.Linear(clf_hidden_dim, 1), use_spectral_norm),
        )

    def _encode_chain(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        h = self.token_encoder(x) * mask.unsqueeze(-1).to(x.dtype)
        for blk in self.motif_blocks:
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

        h_a = self._encode_chain(x_a, mask_a)
        h_b = self._encode_chain(x_b, mask_b)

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
        m_raw = 0.5 * (
            torch.matmul(qa, kb.transpose(-1, -2))
            + torch.matmul(ka, qb.transpose(-1, -2))
        ) * scale

        pair_mask_bool = mask_a[:, None, :, None] & mask_b[:, None, None, :]
        pair_mask = pair_mask_bool.to(m_raw.dtype)
        m_refined = self.patch_refiner(m_raw, pair_mask)

        m32 = m_refined.float()
        neg_inf = -1e4
        m_masked = m32.masked_fill(~pair_mask_bool, neg_inf)

        # Sparse binding-patch statistics
        flat = m_masked.view(bsz, self.num_heads, la * lb)
        max_pool = flat.amax(dim=-1)

        k_patch = min(self.topk_patches, la * lb)
        topk_vals = torch.topk(flat, k=k_patch, dim=-1).values
        topk_valid = (topk_vals > (neg_inf * 0.5)).float()
        topk_patch = (topk_vals * topk_valid).sum(dim=-1) / topk_valid.sum(dim=-1).clamp(min=1.0)

        valid_counts = pair_mask_bool.float().sum(dim=(-1, -2)).clamp(min=1.0)
        lse_pool = torch.logsumexp(flat, dim=-1) - torch.log(valid_counts)

        row_max = m_masked.amax(dim=-1)
        col_max = m_masked.amax(dim=-2)
        rm_top = torch.topk(row_max, k=min(self.topk_chain, la), dim=-1).values
        cm_top = torch.topk(col_max, k=min(self.topk_chain, lb), dim=-1).values
        rm_val = (rm_top > (neg_inf * 0.5)).float()
        cm_val = (cm_top > (neg_inf * 0.5)).float()
        row_pool = (rm_top * rm_val).sum(dim=-1) / rm_val.sum(dim=-1).clamp(min=1.0)
        col_pool = (cm_top * cm_val).sum(dim=-1) / cm_val.sum(dim=-1).clamp(min=1.0)
        chain_pool = 0.5 * (row_pool + col_pool)

        patch_feats = torch.cat([max_pool, topk_patch, lse_pool, chain_pool], dim=-1)

        # Contact-attended interface context + reciprocal partner cross-gating
        attn_map = m_masked.mean(dim=1)  # [B, La, Lb]
        w_a = F.softmax(attn_map.amax(dim=-1), dim=-1)
        w_b = F.softmax(attn_map.amax(dim=-2), dim=-1)
        c_a = torch.bmm(w_a.unsqueeze(1), h_a.float()).squeeze(1).to(x_a.dtype)
        c_b = torch.bmm(w_b.unsqueeze(1), h_b.float()).squeeze(1).to(x_b.dtype)

        u_a = F.normalize(c_a * (0.5 + self.partner_gate(c_b)), p=2, dim=-1)
        u_b = F.normalize(c_b * (0.5 + self.partner_gate(c_a)), p=2, dim=-1)
        ctx_feat = self.context_interaction(u_a, u_b)

        pair_feat = torch.cat([patch_feats.to(x_a.dtype), ctx_feat], dim=-1)
        logits = self.classifier(pair_feat).squeeze(-1)

        aux_loss = None
        if self.training and self.sparsity_weight > 0.0:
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
