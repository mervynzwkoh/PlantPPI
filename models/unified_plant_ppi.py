"""Unified Dual-Pathway Architecture (UnifiedPlantPPI) for Joint Arabidopsis & Cross-Species Pareto Front.

Unifies:
  - Pathway 1 (Plant-Adapted Structural Interface — Phase 2 Winner):
      Multi-PLM `tok64` (ESM-2 + ESM-C + ProstT5 3Di) -> Multi-Kernel Motif CNN (3,7,15) + SE
      -> Symmetric 64x64 Lock-and-Key Contact-Patch BAN -> Sparse Patch Pooling + Cross-Gated Context.
  - Pathway 2 (Universal Paired-Chain Prior — PPLM Inter-Chain Attention + Zero-Shot Logit):
      Projects PPLM 660-head `max + mean` inter-chain attention into the unified fusion head
      (with paired-stream dropout p=0.25 to prevent co-adaptation) and anchors decisions to the
      C1-calibrated frozen zero-shot universal prior `z_zs_cal`.
  - Unsupervised C1-Only OOD Trust Gate:
      Combines C1 cosine k-NN embedding distance with a built-in SNGP epistemic variance head
      to dynamically blend `(1 - gamma) * z_zs_cal + gamma * z_unified_cal`, keeping Arabidopsis
      C2/C3 at/above Phase 2 SOTA while protecting and boosting cross-species Rice generalization.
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
from models.residue_ban_contact import MaskedDepthwiseSeparableBlock, Symmetric2DPatchRefiner
from models.spectral_bilinear import MultiModalityEncoder, SymmetricLockAndKeyBilinear
from models.tuna_sngp import RandomFeatureGaussianProcess


def _maybe_sn(layer: nn.Module, use_sn: bool) -> nn.Module:
    return spectral_norm(layer) if use_sn else layer


@register_model("unified_plant_ppi")
class UnifiedPlantPPI(BasePPIModel):
    """
    Unified Dual-Pathway Plant PPI Architecture with SNGP Uncertainty & OOD-Gated Anchoring.

    Strictly order-invariant (`f(A, B) == f(B, A)`) and padding-invariant by construction.
    Supports graceful single-chain fallback when paired inter-chain priors are absent.
    """

    input_type: str = "unified"

    def __init__(
        self,
        embed_dim: int = 3456,
        modality_dims: Optional[Sequence[int]] = None,
        inter_dim: int = 1320,
        d_model: int = 256,
        inter_hidden_dim: int = 256,
        encoder_type: str = "depthwise",
        depthwise_kernels: Sequence[int] = (3, 5),
        kernels: Sequence[int] = (3, 7, 15),
        num_motif_blocks: int = 2,
        num_heads: int = 4,
        head_dim: int = 64,
        topk_patches: int = 8,
        topk_chain: int = 4,
        bilinear_rank: int = 128,
        gp_input_dim: int = 256,
        num_inducing: int = 512,
        gp_scale: float = 2.0,
        ridge_penalty: float = 1.0,
        dropout: float = 0.25,
        inter_dropout: float = 0.25,
        use_spectral_norm: bool = True,
        sparsity_weight: float = 0.01,
        anchor_mode: str = "ood_gated",
        residual_scale: float = 4.0,
    ) -> None:
        super().__init__()
        self.inter_dim = int(inter_dim)
        self.encoder_type = str(encoder_type).lower()
        self.num_heads = int(num_heads)
        self.head_dim = int(head_dim)
        self.topk_patches = int(topk_patches)
        self.topk_chain = int(topk_chain)
        self.inter_dropout = float(inter_dropout)
        self.sparsity_weight = float(sparsity_weight)
        self.anchor_mode = str(anchor_mode).lower()
        self.residual_scale = float(residual_scale)

        if self.encoder_type not in ("depthwise", "motif"):
            raise ValueError(
                f"Invalid encoder_type '{encoder_type}'. Choose from: depthwise, motif"
            )
        if self.anchor_mode not in ("ood_gated", "bounded_residual", "feature_fusion_only"):
            raise ValueError(
                f"Invalid anchor_mode '{anchor_mode}'. "
                "Choose from: ood_gated, bounded_residual, feature_fusion_only"
            )

        # --- Pathway 1: Multi-PLM Contact-Patch BAN (Phase 2/2.5 Winner) ---
        self.token_encoder = MultiModalityEncoder(
            embed_dim=embed_dim,
            hidden_dim=d_model,
            modality_dims=modality_dims,
            dropout=dropout,
            use_sn=use_spectral_norm,
        )
        if self.encoder_type == "depthwise":
            self.seq_blocks = nn.ModuleList(
                [
                    MaskedDepthwiseSeparableBlock(
                        d_model, kernel_size=int(k), dropout=dropout, use_sn=use_spectral_norm
                    )
                    for k in depthwise_kernels
                ]
            )
            self.partner_gate = None
            self.context_interaction = None
            ctx_out_dim = d_model * 2 + 1
        else:
            self.seq_blocks = nn.ModuleList(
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
            ctx_out_dim = self.context_interaction.out_dim
        self.seq_norm = nn.LayerNorm(d_model)

        proj_dim = self.num_heads * self.head_dim
        self.q_proj = _maybe_sn(nn.Linear(d_model, proj_dim, bias=False), use_spectral_norm)
        self.k_proj = _maybe_sn(nn.Linear(d_model, proj_dim, bias=False), use_spectral_norm)
        self.log_scale = nn.Parameter(torch.full((1, self.num_heads, 1, 1), math.log(4.0)))
        self.patch_refiner = Symmetric2DPatchRefiner(self.num_heads, dropout=dropout * 0.5)

        # --- Pathway 2: Paired Inter-Chain Attention Encoder ---
        self.inter_encoder = nn.Sequential(
            nn.LayerNorm(self.inter_dim),
            _maybe_sn(nn.Linear(self.inter_dim, inter_hidden_dim), use_spectral_norm),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.LayerNorm(inter_hidden_dim),
        )
        self.inter_gate = nn.Sequential(
            nn.Linear(inter_hidden_dim, 1),
            nn.Sigmoid(),
        )

        # --- Unified Pair Latent & Dual Classifier + SNGP Epistemic Head ---
        fused_in_dim = self.num_heads * 4 + ctx_out_dim + inter_hidden_dim
        self.pair_fusion = nn.Sequential(
            nn.LayerNorm(fused_in_dim),
            _maybe_sn(nn.Linear(fused_in_dim, gp_input_dim), use_spectral_norm),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.LayerNorm(gp_input_dim),
        )
        self.unified_head = _maybe_sn(nn.Linear(gp_input_dim, 1), use_spectral_norm)

        # Built-in lightweight SNGP head strictly for epistemic OOD variance estimation
        self.gp_head = RandomFeatureGaussianProcess(
            in_features=gp_input_dim,
            num_inducing=num_inducing,
            gp_scale=gp_scale,
            ridge_penalty=ridge_penalty,
            mean_field_factor=math.pi / 8.0,
        )

        # C1-calibrated log-odds alignment buffers (fitted strictly on C1 validation)
        self.register_buffer("zs_temp", torch.tensor(1.0, dtype=torch.float32))
        self.register_buffer("zs_bias", torch.tensor(0.0, dtype=torch.float32))
        self.register_buffer("unified_temp", torch.tensor(1.0, dtype=torch.float32))
        self.register_buffer("unified_bias", torch.tensor(0.0, dtype=torch.float32))

    def set_prior_calibration(self, temp: float, bias: float) -> None:
        self.zs_temp.fill_(float(temp))
        self.zs_bias.fill_(float(bias))

    def set_unified_calibration(self, temp: float, bias: float) -> None:
        self.unified_temp.fill_(float(temp))
        self.unified_bias.fill_(float(bias))

    def _encode_chain(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        h = self.token_encoder(x) * mask.unsqueeze(-1).to(x.dtype)
        for blk in self.seq_blocks:
            h = blk(h, mask)
        return self.seq_norm(h) * mask.unsqueeze(-1).to(x.dtype)

    def _compute_pair_latent(
        self,
        x_a: torch.Tensor,
        x_b: torch.Tensor,
        mask_a: Optional[torch.Tensor] = None,
        mask_b: Optional[torch.Tensor] = None,
        inter_feat: Optional[torch.Tensor] = None,
        has_prior: Optional[torch.Tensor] = None,
    ):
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

        # Sparse contact-patch statistics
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

        # Contact-attended interface summary (clean BAN context by default)
        attn_map = m_masked.mean(dim=1)
        w_a = F.softmax(attn_map.amax(dim=-1), dim=-1)
        w_b = F.softmax(attn_map.amax(dim=-2), dim=-1)
        c_a = torch.bmm(w_a.unsqueeze(1), h_a.float()).squeeze(1)
        c_b = torch.bmm(w_b.unsqueeze(1), h_b.float()).squeeze(1)

        if self.encoder_type == "depthwise":
            cos_c = F.cosine_similarity(c_a, c_b, dim=-1).unsqueeze(-1)
            ctx_feat = torch.cat([c_a * c_b, (c_a - c_b).abs(), cos_c], dim=-1).to(x_a.dtype)
        else:
            c_a_t = c_a.to(x_a.dtype)
            c_b_t = c_b.to(x_b.dtype)
            u_a = F.normalize(c_a_t * (0.5 + self.partner_gate(c_b_t)), p=2, dim=-1)
            u_b = F.normalize(c_b_t * (0.5 + self.partner_gate(c_a_t)), p=2, dim=-1)
            ctx_feat = self.context_interaction(u_a, u_b)

        # Pathway 2: Paired inter-chain attention features (with dropout & fallback)
        if inter_feat is not None:
            inter_h = self.inter_encoder(inter_feat.to(x_a.dtype))
            inter_h = inter_h * self.inter_gate(inter_h)
            if has_prior is not None:
                inter_h = inter_h * has_prior.to(x_a.dtype).unsqueeze(-1)
            if self.training and self.inter_dropout > 0.0:
                keep = (
                    torch.rand((bsz, 1), device=x_a.device) >= self.inter_dropout
                ).to(x_a.dtype)
                inter_h = inter_h * keep / max(1e-4, 1.0 - self.inter_dropout)
        else:
            inter_h = torch.zeros(
                (bsz, self.inter_encoder[1].out_features),
                dtype=x_a.dtype,
                device=x_a.device,
            )

        fused = torch.cat([patch_feats.to(x_a.dtype), ctx_feat, inter_h], dim=-1)
        h_pair = self.pair_fusion(fused)
        return h_pair, m32, pair_mask_bool

    @torch.no_grad()
    def fit_gp_covariance(self, train_loader, device: torch.device) -> None:
        """Fit exact Laplace precision/covariance on the unified pair latent `h_pair`."""
        was_training = self.training
        self.eval()
        self.gp_head.reset_precision()

        for batch in train_loader:
            if len(batch) == 8:
                x_a, mask_a, x_b, mask_b, inter_feat, _, has_prior, _ = batch
                x_a, mask_a = x_a.to(device), mask_a.to(device)
                x_b, mask_b = x_b.to(device), mask_b.to(device)
                inter_feat = inter_feat.to(device)
                has_prior = has_prior.to(device)
            else:
                x_a, mask_a, x_b, mask_b, _ = batch
                x_a, mask_a = x_a.to(device), mask_a.to(device)
                x_b, mask_b = x_b.to(device), mask_b.to(device)
                inter_feat = None
                has_prior = None

            h_pair, _, _ = self._compute_pair_latent(
                x_a, x_b, mask_a=mask_a, mask_b=mask_b, inter_feat=inter_feat, has_prior=has_prior
            )
            phi = self.gp_head.compute_rff(h_pair)
            mu = self.gp_head.beta(phi.to(self.gp_head.beta.weight.dtype)).squeeze(-1).float()
            probs = torch.sigmoid(mu)
            self.gp_head.update_precision(phi, probs)

        self.gp_head.finalize_covariance()
        if was_training:
            self.train()

    def apply_anchored_fusion(
        self,
        z_unified: torch.Tensor,
        zs_logit: Optional[torch.Tensor] = None,
        has_prior: Optional[torch.Tensor] = None,
        trust_gamma: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Apply calibrated OOD-gated or bounded-residual anchoring."""
        z_u = z_unified.float()
        if (
            self.anchor_mode == "feature_fusion_only"
            or zs_logit is None
        ):
            return z_u

        z_zs_cal = zs_logit.float() / self.zs_temp.clamp(min=1e-4) + self.zs_bias
        prior_mask = (
            has_prior.float()
            if has_prior is not None
            else torch.ones_like(z_u)
        )

        if self.anchor_mode == "bounded_residual":
            z_res = z_zs_cal + self.residual_scale * torch.tanh(
                z_u / max(1e-4, self.residual_scale)
            )
            return torch.where(prior_mask > 0.5, z_res, z_u)

        # `ood_gated` mode: during training (trust_gamma is None), optimize z_unified directly
        # so SGD cannot collapse the OOD gate; at eval, blend calibrated log-odds using gamma.
        if trust_gamma is None:
            return z_u

        z_u_cal = z_u / self.unified_temp.clamp(min=1e-4) + self.unified_bias
        g = trust_gamma.float().clamp(0.0, 1.0)
        z_blend = (1.0 - g) * z_zs_cal + g * z_u_cal
        return torch.where(prior_mask > 0.5, z_blend, z_u_cal)

    def forward_with_aux(
        self,
        x_a: torch.Tensor,
        x_b: torch.Tensor,
        mask_a: Optional[torch.Tensor] = None,
        mask_b: Optional[torch.Tensor] = None,
        inter_feat: Optional[torch.Tensor] = None,
        zs_logit: Optional[torch.Tensor] = None,
        has_prior: Optional[torch.Tensor] = None,
        trust_gamma: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> Dict[str, torch.Tensor]:
        h_pair, m32, pair_mask_bool = self._compute_pair_latent(
            x_a,
            x_b,
            mask_a=mask_a,
            mask_b=mask_b,
            inter_feat=inter_feat,
            has_prior=has_prior,
        )
        z_unified = self.unified_head(h_pair).squeeze(-1)
        gp_out = self.gp_head(h_pair)

        logits = self.apply_anchored_fusion(
            z_unified=z_unified,
            zs_logit=zs_logit,
            has_prior=has_prior,
            trust_gamma=trust_gamma,
        )

        aux_loss = None
        if self.training and self.sparsity_weight > 0.0:
            contact_probs = torch.sigmoid(m32) * pair_mask_bool.float()
            mean_density = contact_probs.sum() / (
                pair_mask_bool.float().sum().clamp(min=1.0) * self.num_heads
            )
            aux_loss = self.sparsity_weight * mean_density

        return {
            "logits": logits,
            "z_unified": z_unified.float(),
            "gp_logits": gp_out["logits"],
            "gp_variance": gp_out["gp_variance"],
            "aux_loss": aux_loss,
            "contact_map": m32.mean(dim=1),
        }

    def forward(
        self,
        x_a: torch.Tensor,
        x_b: torch.Tensor,
        mask_a: Optional[torch.Tensor] = None,
        mask_b: Optional[torch.Tensor] = None,
        inter_feat: Optional[torch.Tensor] = None,
        zs_logit: Optional[torch.Tensor] = None,
        has_prior: Optional[torch.Tensor] = None,
        trust_gamma: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> torch.Tensor:
        return self.forward_with_aux(
            x_a,
            x_b,
            mask_a=mask_a,
            mask_b=mask_b,
            inter_feat=inter_feat,
            zs_logit=zs_logit,
            has_prior=has_prior,
            trust_gamma=trust_gamma,
            **kwargs,
        )["logits"]
