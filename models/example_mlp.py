"""Reference template showing how to implement and register a new PPI architecture."""

import torch
import torch.nn as nn

from models import register_model
from models.base import BasePPIModel


@register_model("example_mlp")
class ExamplePairMLP(BasePPIModel):
    """
    Symmetric pair MLP baseline/template operating on per-protein embeddings.

    Constructs order-invariant pair features `[x_a * x_b, |x_a - x_b|]`
    and predicts interaction logits.
    """

    def __init__(
        self,
        embed_dim: int = 1280,
        hidden_dims: tuple = (512, 128),
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        in_dim = embed_dim * 2
        layers = []
        for h_dim in hidden_dims:
            layers.extend(
                [
                    nn.Linear(in_dim, h_dim),
                    nn.LayerNorm(h_dim),
                    nn.GELU(),
                    nn.Dropout(dropout),
                ]
            )
            in_dim = h_dim
        layers.append(nn.Linear(in_dim, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x_a: torch.Tensor, x_b: torch.Tensor) -> torch.Tensor:
        pair_feat = torch.cat([x_a * x_b, torch.abs(x_a - x_b)], dim=-1)
        return self.net(pair_feat).squeeze(-1)
