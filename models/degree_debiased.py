"""Node-Degree Disentangled PPI architecture to mitigate hub shortcutting."""

from typing import Dict, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import spectral_norm

from models import register_model
from models.base import BasePPIModel
from models.spectral_bilinear import (
    MultiModalityEncoder,
    SpectralResidualBlock,
    SymmetricLockAndKeyBilinear,
)


def _maybe_sn(layer: nn.Module, use_sn: bool) -> nn.Module:
    return spectral_norm(layer) if use_sn else layer


@register_model("degree_debiased_ppi")
class DegreeDebiasedPPI(BasePPIModel):
    """
    Anti-shortcut PPI architecture that explicitly disentangles pairwise compatibility
    from single-protein node propensity (hubness / species background bias).

    During training:
        `s_train(A, B) = f_pair(A, B) + train_node_weight * (g_node(A) + g_node(B))`
    At inference (`eval()`):
        `s_eval(A, B)  = f_pair(A, B) + eval_node_weight  * (g_node(A) + g_node(B))`
    where `eval_node_weight = 0.0` by default, dropping Arabidopsis hub bias so
    unseen-protein (C3) and cross-species (Rice) predictions rely solely on `f_pair`.
    """

    input_type: str = "pooled"

    def __init__(
        self,
        embed_dim: int = 1280,
        modality_dims: Optional[Sequence[int]] = None,
        hidden_dim: int = 512,
        pair_dim: int = 256,
        node_dim: int = 128,
        num_res_blocks: int = 1,
        bilinear_rank: int = 128,
        clf_hidden_dim: int = 256,
        dropout: float = 0.25,
        use_spectral_norm: bool = True,
        train_node_weight: float = 1.0,
        eval_node_weight: float = 0.0,
    ) -> None:
        super().__init__()
        self.train_node_weight = float(train_node_weight)
        self.eval_node_weight = float(eval_node_weight)

        self.shared_encoder = MultiModalityEncoder(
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

        # Pairwise compatibility subspace (hyperspherical L2-normalized)
        self.pair_proj = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            _maybe_sn(nn.Linear(hidden_dim, pair_dim), use_spectral_norm),
            nn.GELU(),
            nn.Dropout(dropout),
            _maybe_sn(nn.Linear(pair_dim, pair_dim), use_spectral_norm),
        )
        self.interaction = SymmetricLockAndKeyBilinear(
            dim=pair_dim,
            bilinear_rank=bilinear_rank,
            use_sn=use_spectral_norm,
        )
        self.pair_classifier = nn.Sequential(
            nn.LayerNorm(self.interaction.out_dim),
            _maybe_sn(
                nn.Linear(self.interaction.out_dim, clf_hidden_dim), use_spectral_norm
            ),
            nn.GELU(),
            nn.Dropout(dropout),
            _maybe_sn(nn.Linear(clf_hidden_dim, 1), use_spectral_norm),
        )

        # Node-prior / hubness absorption subspace
        self.node_proj = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, node_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.node_head = nn.Linear(node_dim, 1)

    def _encode_branches(self, x: torch.Tensor):
        h = self.shared_encoder(x)
        for blk in self.res_blocks:
            h = blk(h)
        z_pair = F.normalize(self.pair_proj(h), p=2, dim=-1)
        z_node = self.node_proj(h)
        node_logit = self.node_head(z_node).squeeze(-1)
        return z_pair, z_node, node_logit

    def forward_with_aux(
        self, x_a: torch.Tensor, x_b: torch.Tensor, **kwargs
    ) -> Dict[str, torch.Tensor]:
        z_pair_a, z_node_a, node_a = self._encode_branches(x_a)
        z_pair_b, z_node_b, node_b = self._encode_branches(x_b)

        pair_feat = self.interaction(z_pair_a, z_pair_b)
        pair_logits = self.pair_classifier(pair_feat).squeeze(-1)
        node_sum = node_a + node_b

        weight = self.train_node_weight if self.training else self.eval_node_weight
        logits = pair_logits + weight * node_sum

        return {
            "logits": logits,
            "pair_logits": pair_logits,
            "node_a": node_a,
            "node_b": node_b,
            "node_sum": node_sum,
            "z_pair": torch.cat([z_pair_a, z_pair_b], dim=0),
            "z_node": torch.cat([z_node_a, z_node_b], dim=0),
        }

    def forward(self, x_a: torch.Tensor, x_b: torch.Tensor, **kwargs) -> torch.Tensor:
        return self.forward_with_aux(x_a, x_b, **kwargs)["logits"]
