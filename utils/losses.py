"""Pluggable loss functions for imbalanced and debiased PPI prediction."""

from typing import Any, Dict, Optional, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


def _smooth_targets(targets: torch.Tensor, label_smoothing: float) -> torch.Tensor:
    if label_smoothing <= 0.0:
        return targets
    return targets * (1.0 - label_smoothing) + 0.5 * label_smoothing


def _extract_logits(output: Union[torch.Tensor, Dict[str, torch.Tensor]]) -> torch.Tensor:
    if isinstance(output, dict):
        return output["logits"].reshape(-1)
    return output.reshape(-1)


def _add_aux_loss(
    loss: torch.Tensor,
    output: Union[torch.Tensor, Dict[str, torch.Tensor]],
    targets: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if isinstance(output, dict):
        if output.get("aux_loss") is not None:
            loss = loss + output["aux_loss"]
        if output.get("gp_logits") is not None and targets is not None:
            gp_bce = F.binary_cross_entropy_with_logits(
                output["gp_logits"].float().reshape(-1),
                targets.float().reshape(-1),
            )
            loss = loss + 0.2 * gp_bce
    return loss


class SmoothedBCEWithLogitsLoss(nn.Module):
    """Binary cross-entropy with optional positive class weighting and label smoothing."""

    def __init__(
        self,
        pos_weight: Optional[float] = None,
        label_smoothing: float = 0.0,
    ) -> None:
        super().__init__()
        self.pos_weight_val = pos_weight
        self.label_smoothing = float(label_smoothing)

    def forward(
        self,
        output: Union[torch.Tensor, Dict[str, torch.Tensor]],
        targets: torch.Tensor,
    ) -> torch.Tensor:
        logits = _extract_logits(output)
        y = _smooth_targets(targets.float().reshape(-1), self.label_smoothing)
        pw = (
            torch.tensor([self.pos_weight_val], device=logits.device, dtype=logits.dtype)
            if self.pos_weight_val is not None
            else None
        )
        return _add_aux_loss(
            F.binary_cross_entropy_with_logits(logits, y, pos_weight=pw),
            output,
            targets=targets,
        )


class BinaryFocalLoss(nn.Module):
    """Binary Focal Loss with optional alpha weighting and label smoothing."""

    def __init__(
        self,
        alpha: Optional[float] = None,
        gamma: float = 2.0,
        label_smoothing: float = 0.0,
    ) -> None:
        super().__init__()
        self.alpha = alpha
        self.gamma = float(gamma)
        self.label_smoothing = float(label_smoothing)

    def forward(
        self,
        output: Union[torch.Tensor, Dict[str, torch.Tensor]],
        targets: torch.Tensor,
    ) -> torch.Tensor:
        logits = _extract_logits(output)
        y_raw = targets.float().reshape(-1)
        y = _smooth_targets(y_raw, self.label_smoothing)

        bce = F.binary_cross_entropy_with_logits(logits, y, reduction="none")
        probs = torch.sigmoid(logits)
        pt = torch.where(y_raw >= 0.5, probs, 1.0 - probs).clamp(1e-6, 1.0 - 1e-6)
        focal_factor = (1.0 - pt).pow(self.gamma)

        loss = focal_factor * bce
        if self.alpha is not None:
            alpha_t = torch.where(
                y_raw >= 0.5,
                torch.full_like(y_raw, float(self.alpha)),
                torch.full_like(y_raw, 1.0 - float(self.alpha)),
            )
            loss = alpha_t * loss
        return _add_aux_loss(loss.mean(), output, targets=targets)


class AsymmetricFocalLoss(nn.Module):
    """Asymmetric Loss (ASL) tailored to 1:10 positive:negative PPI imbalance."""

    def __init__(
        self,
        gamma_pos: float = 0.0,
        gamma_neg: float = 2.0,
        clip_neg: float = 0.05,
        label_smoothing: float = 0.0,
    ) -> None:
        super().__init__()
        self.gamma_pos = float(gamma_pos)
        self.gamma_neg = float(gamma_neg)
        self.clip_neg = float(clip_neg)
        self.label_smoothing = float(label_smoothing)

    def forward(
        self,
        output: Union[torch.Tensor, Dict[str, torch.Tensor]],
        targets: torch.Tensor,
    ) -> torch.Tensor:
        logits = _extract_logits(output)
        y_raw = targets.float().reshape(-1)
        y = _smooth_targets(y_raw, self.label_smoothing)

        probs = torch.sigmoid(logits)
        xs_pos = probs.clamp(1e-6, 1.0 - 1e-6)
        xs_neg = (1.0 - probs + self.clip_neg).clamp(max=1.0).clamp(1e-6, 1.0)

        los_pos = y * torch.log(xs_pos)
        los_neg = (1.0 - y) * torch.log(xs_neg)
        loss = -(los_pos + los_neg)

        if self.gamma_pos > 0.0 or self.gamma_neg > 0.0:
            pt = xs_pos * y + xs_neg * (1.0 - y)
            gamma = self.gamma_pos * y + self.gamma_neg * (1.0 - y)
            loss = loss * (1.0 - pt).clamp(min=0.0).pow(gamma)

        return _add_aux_loss(loss.mean(), output, targets=targets)


class BCERankingHybridLoss(nn.Module):
    """
    Hybrid BCE + differentiable pairwise ranking loss directly targeting AUPRC/AUROC.

    Penalizes any in-batch negative logit that falls within `margin` of a positive logit.
    """

    def __init__(
        self,
        lambda_rank: float = 0.5,
        margin: float = 1.0,
        pos_weight: Optional[float] = None,
        label_smoothing: float = 0.0,
    ) -> None:
        super().__init__()
        self.bce = SmoothedBCEWithLogitsLoss(
            pos_weight=pos_weight, label_smoothing=label_smoothing
        )
        self.lambda_rank = float(lambda_rank)
        self.margin = float(margin)

    def forward(
        self,
        output: Union[torch.Tensor, Dict[str, torch.Tensor]],
        targets: torch.Tensor,
    ) -> torch.Tensor:
        logits = _extract_logits(output)
        y = targets.float().reshape(-1)
        loss = self.bce(logits, y)

        if self.lambda_rank > 0.0:
            pos_logits = logits[y >= 0.5]
            neg_logits = logits[y < 0.5]
            if pos_logits.numel() > 0 and neg_logits.numel() > 0:
                diff = pos_logits.unsqueeze(1) - neg_logits.unsqueeze(0)
                rank_loss = F.softplus(self.margin - diff).mean()
                loss = loss + self.lambda_rank * rank_loss

        return _add_aux_loss(loss, output, targets=targets)


class DegreeDebiasedLoss(nn.Module):
    """
    Composite anti-shortcut loss for `DegreeDebiasedPPI`.

    Combines:
      1. Full training logit loss: `L_base(f_pair + lambda_node * (g_a + g_b), y)`
      2. Pure pairwise compatibility loss: `beta_pair * L_base(f_pair, y)`
      3. Squared Pearson correlation penalty between `f_pair` and `g_a + g_b`
      4. Subspace orthogonality penalty between normalized `z_pair` and `z_node`
    """

    def __init__(
        self,
        base_loss: nn.Module,
        beta_pair: float = 0.5,
        beta_decorr: float = 0.2,
        beta_ortho: float = 0.05,
    ) -> None:
        super().__init__()
        self.base_loss = base_loss
        self.beta_pair = float(beta_pair)
        self.beta_decorr = float(beta_decorr)
        self.beta_ortho = float(beta_ortho)

    @staticmethod
    def _squared_corr(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        a_c = a - a.mean()
        b_c = b - b.mean()
        denom = torch.sqrt((a_c.pow(2).sum() + 1e-8) * (b_c.pow(2).sum() + 1e-8))
        corr = (a_c * b_c).sum() / denom
        return corr.pow(2)

    @staticmethod
    def _subspace_ortho(z_pair: torch.Tensor, z_node: torch.Tensor) -> torch.Tensor:
        zp = F.normalize(z_pair - z_pair.mean(dim=0, keepdim=True), dim=-1)
        zn = F.normalize(z_node - z_node.mean(dim=0, keepdim=True), dim=-1)
        cross = (zp.transpose(0, 1) @ zn) / max(1, zp.shape[0])
        return cross.pow(2).mean()

    def forward(
        self,
        output: Union[torch.Tensor, Dict[str, torch.Tensor]],
        targets: torch.Tensor,
    ) -> torch.Tensor:
        if not isinstance(output, dict) or "pair_logits" not in output:
            return self.base_loss(output, targets)

        full_logits = output["logits"].reshape(-1)
        pair_logits = output["pair_logits"].reshape(-1)
        node_sum = output["node_sum"].reshape(-1)

        loss = self.base_loss(full_logits, targets)
        if self.beta_pair > 0.0:
            loss = loss + self.beta_pair * self.base_loss(pair_logits, targets)

        if self.beta_decorr > 0.0 and pair_logits.numel() >= 4:
            loss = loss + self.beta_decorr * self._squared_corr(pair_logits, node_sum)

        if (
            self.beta_ortho > 0.0
            and "z_pair" in output
            and "z_node" in output
            and output["z_pair"].shape[0] >= 4
        ):
            loss = loss + self.beta_ortho * self._subspace_ortho(
                output["z_pair"], output["z_node"]
            )

        if "aux_loss" in output and output["aux_loss"] is not None:
            loss = loss + output["aux_loss"]

        return loss


def build_loss(loss_cfg: Optional[Union[str, Dict[str, Any]]] = None) -> nn.Module:
    """Instantiate a loss function from a YAML config string or dict."""
    if loss_cfg is None:
        return SmoothedBCEWithLogitsLoss()
    if isinstance(loss_cfg, str):
        name = loss_cfg.lower()
        kwargs: Dict[str, Any] = {}
    else:
        name = str(loss_cfg.get("name", "bce")).lower()
        kwargs = {k: v for k, v in loss_cfg.items() if k != "name"}

    if name == "bce":
        return SmoothedBCEWithLogitsLoss(**kwargs)
    if name == "focal":
        return BinaryFocalLoss(**kwargs)
    if name == "asymmetric_focal":
        return AsymmetricFocalLoss(**kwargs)
    if name == "bce_ranking":
        return BCERankingHybridLoss(**kwargs)
    if name == "degree_debiased":
        base_cfg = kwargs.pop("base_loss", {"name": "bce_ranking"})
        base_loss = build_loss(base_cfg)
        return DegreeDebiasedLoss(base_loss=base_loss, **kwargs)
    raise ValueError(
        f"Unknown loss '{name}'. Supported: bce, focal, asymmetric_focal, "
        f"bce_ranking, degree_debiased"
    )
