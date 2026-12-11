"""Base class for new PlantPPI model architectures."""

from abc import ABC, abstractmethod

import torch
import torch.nn as nn


class BasePPIModel(nn.Module, ABC):
    """Abstract base interface for pairwise plant PPI models."""

    input_type: str = "pooled"  # "pooled" | "multi_pooled" | "residue" | "paired"

    @abstractmethod
    def forward(self, x_a: torch.Tensor, x_b: torch.Tensor, **kwargs) -> torch.Tensor:
        """Compute raw interaction logits of shape `[batch_size]` for pair inputs `(x_a, x_b)`."""

    def forward_with_aux(
        self, x_a: torch.Tensor, x_b: torch.Tensor, **kwargs
    ) -> dict:
        """Optional hook returning `{'logits': Tensor, ...}` for auxiliary losses or uncertainty."""
        return {"logits": self.forward(x_a, x_b, **kwargs)}

    def predict_proba(
        self, x_a: torch.Tensor, x_b: torch.Tensor, **kwargs
    ) -> torch.Tensor:
        """Return interaction probabilities in `[0, 1]` of shape `[batch_size]`."""
        return torch.sigmoid(self.forward(x_a, x_b, **kwargs))
