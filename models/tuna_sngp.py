"""TUnA-Inspired Uncertainty-Aware Cross-Attention Transformer + SNGP PPI Model.

Inspired by TUnA (Wang Lab, 2024):
  - Spectral-normalized intra-protein self-attention over segment/residue tokens.
  - Shared reciprocal inter-protein cross-attention (A -> B and B -> A symmetrically).
  - Spectral-Normalized Neural Gaussian Process (SNGP) output layer using Random
    Fourier Features (RFF) + exact Laplace precision covariance matrix `Sigma`.
  - At evaluation, applies mean-field GP scaling `mu / sqrt(1 + lambda * sigma^2)`
    so far-OOD cross-species (Rice) non-interactors are pulled back from overconfident
    false positives, directly improving top-K precision (AUPRC).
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


class SpectralMultiheadAttention(nn.Module):
    """Multi-head attention with per-projection spectral normalization."""

    def __init__(
        self,
        d_model: int,
        num_heads: int = 4,
        dropout: float = 0.15,
        use_sn: bool = True,
    ) -> None:
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by num_heads ({num_heads})")
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.q_proj = _maybe_sn(nn.Linear(d_model, d_model), use_sn)
        self.k_proj = _maybe_sn(nn.Linear(d_model, d_model), use_sn)
        self.v_proj = _maybe_sn(nn.Linear(d_model, d_model), use_sn)
        self.out_proj = _maybe_sn(nn.Linear(d_model, d_model), use_sn)
        self.dropout = float(dropout)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        key_valid_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        bsz, lq, _ = query.shape
        lk = key.shape[1]

        q = self.q_proj(query).view(bsz, lq, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(key).view(bsz, lk, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(value).view(bsz, lk, self.num_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(self.head_dim)
        if key_valid_mask is not None:
            # key_valid_mask: [B, Lk] True = valid
            scores = scores.masked_fill(~key_valid_mask[:, None, None, :], -1e4)

        attn = F.softmax(scores.float(), dim=-1).to(query.dtype)
        attn = F.dropout(attn, p=self.dropout, training=self.training)
        out = torch.matmul(attn, v)
        out = out.transpose(1, 2).contiguous().view(bsz, lq, self.d_model)
        return self.out_proj(out)


class SpectralSelfAttentionBlock(nn.Module):
    """Pre-LN Transformer self-attention block with spectral normalization."""

    def __init__(
        self,
        d_model: int,
        num_heads: int = 4,
        ffn_mult: int = 2,
        dropout: float = 0.2,
        use_sn: bool = True,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = SpectralMultiheadAttention(d_model, num_heads, dropout, use_sn)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            _maybe_sn(nn.Linear(d_model, d_model * ffn_mult), use_sn),
            nn.GELU(),
            nn.Dropout(dropout),
            _maybe_sn(nn.Linear(d_model * ffn_mult, d_model), use_sn),
            nn.Dropout(dropout),
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        m = mask.unsqueeze(-1).to(x.dtype)
        h = self.norm1(x)
        x = (x + self.drop(self.attn(h, h, h, key_valid_mask=mask))) * m
        x = (x + self.ffn(self.norm2(x))) * m
        return x


class ReciprocalCrossAttentionBlock(nn.Module):
    """Shared reciprocal cross-attention (`A <- B` and `B <- A`) preserving exact symmetry."""

    def __init__(
        self,
        d_model: int,
        num_heads: int = 4,
        ffn_mult: int = 2,
        dropout: float = 0.2,
        use_sn: bool = True,
    ) -> None:
        super().__init__()
        self.norm_q = nn.LayerNorm(d_model)
        self.norm_kv = nn.LayerNorm(d_model)
        self.cross_attn = SpectralMultiheadAttention(d_model, num_heads, dropout, use_sn)
        self.norm_ffn = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            _maybe_sn(nn.Linear(d_model, d_model * ffn_mult), use_sn),
            nn.GELU(),
            nn.Dropout(dropout),
            _maybe_sn(nn.Linear(d_model * ffn_mult, d_model), use_sn),
            nn.Dropout(dropout),
        )
        self.drop = nn.Dropout(dropout)

    def forward(
        self,
        x_a: torch.Tensor,
        x_b: torch.Tensor,
        mask_a: torch.Tensor,
        mask_b: torch.Tensor,
    ):
        ma = mask_a.unsqueeze(-1).to(x_a.dtype)
        mb = mask_b.unsqueeze(-1).to(x_b.dtype)

        qa, kva = self.norm_q(x_a), self.norm_kv(x_a)
        qb, kvb = self.norm_q(x_b), self.norm_kv(x_b)

        ctx_a = self.cross_attn(qa, kvb, kvb, key_valid_mask=mask_b)
        ctx_b = self.cross_attn(qb, kva, kva, key_valid_mask=mask_a)

        out_a = (x_a + self.drop(ctx_a)) * ma
        out_b = (x_b + self.drop(ctx_b)) * mb

        out_a = (out_a + self.ffn(self.norm_ffn(out_a))) * ma
        out_b = (out_b + self.ffn(self.norm_ffn(out_b))) * mb
        return out_a, out_b


class RandomFeatureGaussianProcess(nn.Module):
    """
    Spectral-Normalized Neural Gaussian Process (SNGP) output layer.

    Uses Random Fourier Features (RFF) + exact Laplace precision/covariance buffers
    to provide distance-aware, mean-field calibrated binary interaction logits.
    """

    def __init__(
        self,
        in_features: int,
        num_inducing: int = 1024,
        gp_scale: float = 2.0,
        ridge_penalty: float = 1.0,
        mean_field_factor: float = math.pi / 8.0,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.num_inducing = int(num_inducing)
        self.gp_scale = float(gp_scale)
        self.ridge_penalty = float(ridge_penalty)
        self.mean_field_factor = float(mean_field_factor)

        # Frozen Random Fourier Feature parameters
        self.register_buffer("rff_weight", torch.randn(in_features, num_inducing))
        self.register_buffer(
            "rff_bias", torch.rand(num_inducing) * (2.0 * math.pi)
        )

        # Learnable GP linear head
        self.beta = nn.Linear(num_inducing, 1, bias=True)

        # Precision & inverse covariance buffers (stored in float32 inside checkpoints)
        self.register_buffer(
            "precision_matrix",
            torch.eye(num_inducing, dtype=torch.float32) * self.ridge_penalty,
        )
        self.register_buffer(
            "covariance_matrix",
            torch.eye(num_inducing, dtype=torch.float32) / self.ridge_penalty,
        )
        self.register_buffer("cov_fitted", torch.tensor(False, dtype=torch.bool))

    def compute_rff(self, h: torch.Tensor) -> torch.Tensor:
        proj = (h.float() @ self.rff_weight.float()) / max(1e-4, self.gp_scale) + self.rff_bias.float()
        return math.sqrt(2.0 / self.num_inducing) * torch.cos(proj)

    def reset_precision(self) -> None:
        eye = torch.eye(
            self.num_inducing, device=self.precision_matrix.device, dtype=torch.float32
        )
        self.precision_matrix.copy_(eye * self.ridge_penalty)
        self.covariance_matrix.copy_(eye / self.ridge_penalty)
        self.cov_fitted.fill_(False)

    @torch.no_grad()
    def update_precision(self, phi: torch.Tensor, probs: torch.Tensor) -> None:
        phi32 = phi.detach().float()
        w = (probs.detach().float() * (1.0 - probs.detach().float())).clamp(min=1e-6)
        # H += sum_i w_i * phi_i phi_i^T
        self.precision_matrix.add_((phi32 * w.unsqueeze(-1)).transpose(0, 1) @ phi32)

    @torch.no_grad()
    def finalize_covariance(self) -> None:
        eye = torch.eye(
            self.num_inducing, device=self.precision_matrix.device, dtype=torch.float32
        )
        prec = self.precision_matrix.float() + 1e-4 * eye
        self.covariance_matrix.copy_(torch.linalg.inv(prec))
        self.cov_fitted.fill_(True)

    def forward(self, h: torch.Tensor) -> Dict[str, torch.Tensor]:
        phi = self.compute_rff(h)  # [B, num_inducing] float32
        mu = self.beta(phi.to(self.beta.weight.dtype)).squeeze(-1).float()

        if (not self.training) and bool(self.cov_fitted.item()) and self.mean_field_factor > 0.0:
            cov_phi = phi @ self.covariance_matrix.float()
            gp_var = (cov_phi * phi).sum(dim=-1).clamp(min=0.0)
            denom = torch.sqrt(1.0 + self.mean_field_factor * gp_var)
            logits = mu / denom
        else:
            gp_var = torch.zeros_like(mu)
            logits = mu

        return {"logits": logits, "raw_logits": mu, "gp_variance": gp_var, "phi": phi}


@register_model("tuna_sngp")
class TUnASNGPNet(BasePPIModel):
    """
    TUnA-Inspired Spectral-Normalized Cross-Attention Transformer with SNGP Head.

    Strictly order-invariant (`f(A, B) == f(B, A)`) by construction.
    """

    input_type: str = "residue"

    def __init__(
        self,
        embed_dim: int = 1152,
        modality_dims: Optional[Sequence[int]] = None,
        d_model: int = 256,
        num_heads: int = 4,
        num_intra_layers: int = 1,
        num_cross_layers: int = 1,
        gp_input_dim: int = 256,
        num_inducing: int = 1024,
        gp_scale: float = 2.0,
        ridge_penalty: float = 1.0,
        mean_field_factor: float = math.pi / 8.0,
        dropout: float = 0.2,
        use_spectral_norm: bool = True,
    ) -> None:
        super().__init__()
        self.token_encoder = MultiModalityEncoder(
            embed_dim=embed_dim,
            hidden_dim=d_model,
            modality_dims=modality_dims,
            dropout=dropout,
            use_sn=use_spectral_norm,
        )
        self.intra_layers = nn.ModuleList(
            [
                SpectralSelfAttentionBlock(
                    d_model, num_heads=num_heads, dropout=dropout, use_sn=use_spectral_norm
                )
                for _ in range(num_intra_layers)
            ]
        )
        self.cross_layers = nn.ModuleList(
            [
                ReciprocalCrossAttentionBlock(
                    d_model, num_heads=num_heads, dropout=dropout, use_sn=use_spectral_norm
                )
                for _ in range(num_cross_layers)
            ]
        )
        self.attn_pool_score = _maybe_sn(nn.Linear(d_model, 1), use_spectral_norm)

        # Pooled per-chain representation = [attn_pool; max_pool; mean_pool] -> 3 * d_model
        chain_dim = d_model * 3
        # Symmetric pair representation = [h_a * h_b; |h_a - h_b|; 0.5*(h_a + h_b)]
        pair_in_dim = chain_dim * 3
        self.pair_proj = nn.Sequential(
            nn.LayerNorm(pair_in_dim),
            _maybe_sn(nn.Linear(pair_in_dim, gp_input_dim), use_spectral_norm),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.LayerNorm(gp_input_dim),
        )
        self.gp_head = RandomFeatureGaussianProcess(
            in_features=gp_input_dim,
            num_inducing=num_inducing,
            gp_scale=gp_scale,
            ridge_penalty=ridge_penalty,
            mean_field_factor=mean_field_factor,
        )

    def _pool_chain(self, h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        h32 = h.float()
        mf = mask.float().unsqueeze(-1)
        # Masked mean
        mean_p = (h32 * mf).sum(dim=1) / mf.sum(dim=1).clamp(min=1.0)
        # Masked max
        max_p = h32.masked_fill(~mask.unsqueeze(-1), -1e4).amax(dim=1)
        # Masked attentive pool
        scores = self.attn_pool_score(h).squeeze(-1).float().masked_fill(~mask, -1e4)
        weights = F.softmax(scores, dim=-1).unsqueeze(-1)
        attn_p = (h32 * weights).sum(dim=1)
        return torch.cat([attn_p, max_p, mean_p], dim=-1).to(h.dtype)

    def encode_pair_latent(
        self,
        x_a: torch.Tensor,
        x_b: torch.Tensor,
        mask_a: Optional[torch.Tensor] = None,
        mask_b: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        bsz, la, _ = x_a.shape
        lb = x_b.shape[1]
        if mask_a is None:
            mask_a = torch.ones((bsz, la), dtype=torch.bool, device=x_a.device)
        if mask_b is None:
            mask_b = torch.ones((bsz, lb), dtype=torch.bool, device=x_b.device)

        h_a = self.token_encoder(x_a) * mask_a.unsqueeze(-1).to(x_a.dtype)
        h_b = self.token_encoder(x_b) * mask_b.unsqueeze(-1).to(x_b.dtype)

        for blk in self.intra_layers:
            h_a = blk(h_a, mask_a)
            h_b = blk(h_b, mask_b)

        for blk in self.cross_layers:
            h_a, h_b = blk(h_a, h_b, mask_a, mask_b)

        p_a = self._pool_chain(h_a, mask_a)
        p_b = self._pool_chain(h_b, mask_b)
        pair_sym = torch.cat([p_a * p_b, torch.abs(p_a - p_b), 0.5 * (p_a + p_b)], dim=-1)
        return self.pair_proj(pair_sym)

    @torch.no_grad()
    def fit_gp_covariance(self, train_loader, device: torch.device) -> None:
        """Populate exact Laplace precision matrix on training set and invert to Sigma."""
        was_training = self.training
        self.eval()
        self.gp_head.reset_precision()

        for batch in train_loader:
            if len(batch) == 5:
                x_a, mask_a, x_b, mask_b, _ = batch
                x_a, mask_a = x_a.to(device), mask_a.to(device)
                x_b, mask_b = x_b.to(device), mask_b.to(device)
            else:
                x_a, x_b, _ = batch
                x_a, x_b = x_a.to(device), x_b.to(device)
                mask_a = mask_b = None

            h_pair = self.encode_pair_latent(x_a, x_b, mask_a=mask_a, mask_b=mask_b)
            phi = self.gp_head.compute_rff(h_pair)
            mu = self.gp_head.beta(phi.to(self.gp_head.beta.weight.dtype)).squeeze(-1).float()
            probs = torch.sigmoid(mu)
            self.gp_head.update_precision(phi, probs)

        self.gp_head.finalize_covariance()
        if was_training:
            self.train()

    def forward_with_aux(
        self,
        x_a: torch.Tensor,
        x_b: torch.Tensor,
        mask_a: Optional[torch.Tensor] = None,
        mask_b: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> Dict[str, torch.Tensor]:
        h_pair = self.encode_pair_latent(x_a, x_b, mask_a=mask_a, mask_b=mask_b)
        gp_out = self.gp_head(h_pair)
        return {
            "logits": gp_out["logits"],
            "raw_logits": gp_out["raw_logits"],
            "gp_variance": gp_out["gp_variance"],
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
