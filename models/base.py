"""Base class for new PlantPPI model architectures."""

from abc import ABC, abstractmethod

import torch
import torch.nn as nn


class BasePPIModel(nn.Module, ABC):
    """Abstract base interface for pairwise plant PPI models."""

    @abstractmethod
    def forward(self, x_a: torch.Tensor, x_b: torch.Tensor) -> torch.Tensor:
        """Compute raw interaction logits of shape `[batch_size]` for pair inputs `(x_a, x_b)`."""

    def predict_proba(self, x_a: torch.Tensor, x_b: torch.Tensor) -> torch.Tensor:
        """Return interaction probabilities in `[0, 1]` of shape `[batch_size]`."""
        return torch.sigmoid(self.forward(x_a, x_b))
