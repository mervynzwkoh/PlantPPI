"""Submodule-Safe LoRA Adapter & L2-SP Anchored Wrapper for PPLM (Phase 3A).

Wraps `external/PPLM`'s top-K Transformer layers (`self_attn.{q_proj, k_proj, v_proj, out_proj}`)
with zero-initialized `LoRALinear` adapters (requiring zero edits to `external/PPLM/`),
optionally tunes `self_attn.inter_attn_weight` with L2-SP anchoring, and warm-starts the
downstream PPI head from `external/PPLM/weights/ppi_models.pkl` so step-0 predictions are
bit-identical to Zero-Shot PPLM (`0.4297` Rice AUPRC).

A100 40GB Efficiency:
  - Lower frozen layers `0..(N - top_k - 1)` run under `torch.no_grad()` (zero activation RAM).
  - Top LoRA layers `(N - top_k)..(N - 1)` run with autograd and optional gradient checkpointing.
"""

import math
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


class LoRALinear(nn.Module):
    """Drop-in low-rank adapter wrapping a frozen `nn.Linear` with zero-init B matrix."""

    def __init__(
        self,
        base_layer: nn.Linear,
        r: int = 8,
        alpha: float = 16.0,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if r <= 0:
            raise ValueError(f"LoRA rank r must be > 0, got {r}")
        self.base = base_layer
        for p in self.base.parameters():
            p.requires_grad = False

        self.in_features = base_layer.in_features
        self.out_features = base_layer.out_features
        self.r = int(r)
        self.alpha = float(alpha)
        self.scaling = self.alpha / float(self.r)
        self.drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        self.lora_a = nn.Parameter(
            torch.empty(
                (self.r, self.in_features),
                dtype=base_layer.weight.dtype,
                device=base_layer.weight.device,
            )
        )
        self.lora_b = nn.Parameter(
            torch.zeros(
                (self.out_features, self.r),
                dtype=base_layer.weight.dtype,
                device=base_layer.weight.device,
            )
        )
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    @property
    def weight(self) -> torch.Tensor:
        return self.base.weight

    @property
    def bias(self) -> Optional[torch.Tensor]:
        return self.base.bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        lora_out = F.linear(F.linear(self.drop(x), self.lora_a), self.lora_b)
        return base_out + self.scaling * lora_out


def inject_pplm_lora(
    pplm_backbone: nn.Module,
    top_k_layers: int = 8,
    r: int = 8,
    alpha: float = 16.0,
    dropout: float = 0.1,
    target_modules: Sequence[str] = ("q_proj", "k_proj", "v_proj", "out_proj"),
    tune_inter_attn_weight: bool = True,
) -> Dict[str, object]:
    """
    Freeze `pplm_backbone` and inject `LoRALinear` into the top `top_k_layers` attention blocks.

    Returns metadata including `freeze_until`, number of wrapped modules, and trainable counts.
    """
    for p in pplm_backbone.parameters():
        p.requires_grad = False

    n_layers = len(pplm_backbone.layers)
    k = min(max(1, int(top_k_layers)), n_layers)
    freeze_until = n_layers - k

    wrapped = 0
    for layer_idx in range(freeze_until, n_layers):
        layer = pplm_backbone.layers[layer_idx]
        attn = layer.self_attn
        for attr in target_modules:
            orig = getattr(attn, attr, None)
            if isinstance(orig, nn.Linear) and not isinstance(orig, LoRALinear):
                setattr(attn, attr, LoRALinear(orig, r=r, alpha=alpha, dropout=dropout))
                wrapped += 1
        if tune_inter_attn_weight and hasattr(attn, "inter_attn_weight"):
            attn.inter_attn_weight.requires_grad = True

    trainable = sum(p.numel() for p in pplm_backbone.parameters() if p.requires_grad)
    total = sum(p.numel() for p in pplm_backbone.parameters())
    return {
        "freeze_until": freeze_until,
        "num_layers": n_layers,
        "wrapped_linears": wrapped,
        "trainable_params": trainable,
        "total_params": total,
    }


def head_forward_logits(
    ppi_head: nn.Module,
    inter_attn: torch.Tensor,
    intra_a: torch.Tensor,
    intra_b: torch.Tensor,
    embed_a: torch.Tensor,
    embed_b: torch.Tensor,
) -> torch.Tensor:
    """Compute pre-sigmoid logits from `PPI_inter_intra_attn_embed_single_pooling`."""
    inter_h = ppi_head.linear_inter(inter_attn)
    aa_h = ppi_head.linear_intra(intra_a)
    bb_h = ppi_head.linear_intra(intra_b)
    ea_h = ppi_head.linear_embed(embed_a)
    eb_h = ppi_head.linear_embed(embed_b)
    feats = torch.cat([inter_h, aa_h, bb_h, ea_h, eb_h], dim=-1)
    # Strip trailing nn.Sigmoid() from self.mlp for stable BCEWithLogitsLoss
    pre_sigmoid = ppi_head.mlp[:-1](feats)
    return pre_sigmoid.squeeze(-1)


class PPLMLoRAModel(nn.Module):
    """
    End-to-End LoRA-Adapted PPLM with Zero-Shot Head Warm-Start & L2-SP Anchor.

    Runs frozen lower layers (`0..freeze_until-1`) under `torch.no_grad()` and adapts
    top layers (`freeze_until..32`) + warm-started pooling head(s) (`max` or `mean+max`)
    with L2-SP anchor penalty preventing drift from cross-species zero-shot priors.
    """

    def __init__(
        self,
        pplm_backbone: nn.Module,
        pooling_modes: Sequence[str] = ("max", "mean"),
        top_k_layers: int = 8,
        lora_r: int = 8,
        lora_alpha: float = 16.0,
        lora_dropout: float = 0.1,
        tune_inter_attn_weight: bool = True,
        l2_sp_weight: float = 1e-3,
        use_grad_checkpoint: bool = True,
        zero_shot_head_states: Optional[Dict[str, Dict[str, torch.Tensor]]] = None,
    ) -> None:
        super().__init__()
        from pplm_training.ppi_model import PPI_inter_intra_attn_embed_single_pooling

        self.backbone = pplm_backbone
        self.pooling_modes = tuple(pooling_modes)
        self.l2_sp_weight = float(l2_sp_weight)
        self.use_grad_checkpoint = bool(use_grad_checkpoint)

        self.lora_info = inject_pplm_lora(
            self.backbone,
            top_k_layers=top_k_layers,
            r=lora_r,
            alpha=lora_alpha,
            dropout=lora_dropout,
            tune_inter_attn_weight=tune_inter_attn_weight,
        )
        self.freeze_until = int(self.lora_info["freeze_until"])

        self.heads = nn.ModuleDict()
        for mode in self.pooling_modes:
            head = PPI_inter_intra_attn_embed_single_pooling(
                input_dim=self.backbone.num_layers * self.backbone.attention_heads,
                embedding_dim=self.backbone.embed_dim,
            )
            if zero_shot_head_states and mode in zero_shot_head_states:
                head.load_state_dict(zero_shot_head_states[mode])
            self.heads[mode] = head

        # Snapshot initial warm-started head & inter_attn_weight tensors for L2-SP anchor
        self._anchor_params: Dict[str, torch.Tensor] = {}
        self.snapshot_l2_sp_anchors()

    def snapshot_l2_sp_anchors(self) -> None:
        """Store detached copies of warm-started head & inter_attn_weight parameters."""
        self._anchor_params.clear()
        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            if name.startswith("heads.") or name.endswith("inter_attn_weight"):
                self._anchor_params[name] = param.detach().clone()

    def compute_l2_sp_loss(self) -> torch.Tensor:
        """Compute L2-SP penalty anchoring tunable head/gate params to zero-shot init."""
        device = next(self.parameters()).device
        if self.l2_sp_weight <= 0.0 or not self._anchor_params:
            return torch.tensor(0.0, device=device)
        reg = torch.tensor(0.0, device=device)
        for name, param in self.named_parameters():
            if name in self._anchor_params:
                anchor = self._anchor_params[name].to(device=param.device, dtype=param.dtype)
                reg = reg + (param - anchor).pow(2).sum()
        return self.l2_sp_weight * reg

    def _run_backbone_pair(
        self,
        tokens: torch.Tensor,
        inter_chain_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass through PPLM running layers `[0..freeze_until)` under `torch.no_grad()`
        and layers `[freeze_until..N)` with autograd + optional gradient checkpointing.
        """
        padding_mask = tokens.eq(self.backbone.padding_idx)
        attn_weights: List[torch.Tensor] = []

        with torch.no_grad():
            x = self.backbone.embed_scale * self.backbone.embed_tokens(tokens)
            if padding_mask is not None:
                x = x * (1 - padding_mask.unsqueeze(-1).type_as(x))
            x = x.transpose(0, 1)  # [T, B, E]
            pad_arg = padding_mask if padding_mask.any() else None

            for idx in range(self.freeze_until):
                x, attn = self.backbone.layers[idx](
                    x,
                    inter_chain_mask,
                    self_attn_padding_mask=pad_arg,
                    need_head_weights=True,
                )
                attn_weights.append(attn.transpose(1, 0).detach())

        x = x.detach().requires_grad_(self.training)

        for idx in range(self.freeze_until, len(self.backbone.layers)):
            layer = self.backbone.layers[idx]
            if self.training and self.use_grad_checkpoint:
                def _layer_fn(inp, _layer=layer):
                    return _layer(
                        inp,
                        inter_chain_mask,
                        self_attn_padding_mask=pad_arg,
                        need_head_weights=True,
                    )

                x, attn = checkpoint(_layer_fn, x, use_reentrant=False)
            else:
                x, attn = layer(
                    x,
                    inter_chain_mask,
                    self_attn_padding_mask=pad_arg,
                    need_head_weights=True,
                )
            attn_weights.append(attn.transpose(1, 0))

        x = self.backbone.emb_layer_norm_after(x).transpose(0, 1)  # [B, T, E]
        attentions = torch.stack(attn_weights, dim=1)  # [B, L_layers, H, T, T]
        return x, attentions

    def forward_pair(
        self,
        tokens: torch.Tensor,
        inter_chain_mask: torch.Tensor,
        len_a: int,
        len_b: int,
    ) -> torch.Tensor:
        """Compute symmetric interaction logit for a single tokenized `(seqA, seqB)` pair."""
        reps, attns = self._run_backbone_pair(tokens, inter_chain_mask)
        embed_a = reps[0, 1 : len_a + 1, :].float()
        embed_b = reps[0, -(len_b + 1) : -1, :].float()

        att = attns[0].float()  # [L_layers, H, T, T]
        n_heads = att.shape[0] * att.shape[1]
        attn_aa = att[:, :, 1 : len_a + 1, 1 : len_a + 1].reshape(n_heads, len_a, len_a)
        attn_ab = att[:, :, 1 : len_a + 1, -(len_b + 1) : -1].reshape(n_heads, len_a, len_b)
        attn_ba = att[:, :, -(len_b + 1) : -1, 1 : len_a + 1].reshape(n_heads, len_b, len_a)
        attn_bb = att[:, :, -(len_b + 1) : -1, -(len_b + 1) : -1].reshape(n_heads, len_b, len_b)
        inter_attn = 0.5 * (attn_ab + attn_ba.transpose(1, 2))

        mode_logits = []
        for mode in self.pooling_modes:
            if mode == "mean":
                f_inter = inter_attn.mean(dim=(1, 2)).unsqueeze(0)
                f_aa = attn_aa.mean(dim=(1, 2)).unsqueeze(0)
                f_bb = attn_bb.mean(dim=(1, 2)).unsqueeze(0)
                f_ea = embed_a.mean(dim=0).unsqueeze(0)
                f_eb = embed_b.mean(dim=0).unsqueeze(0)
            elif mode == "max":
                f_inter = inter_attn.amax(dim=(1, 2)).unsqueeze(0)
                f_aa = attn_aa.amax(dim=(1, 2)).unsqueeze(0)
                f_bb = attn_bb.amax(dim=(1, 2)).unsqueeze(0)
                f_ea = embed_a.amax(dim=0).unsqueeze(0)
                f_eb = embed_b.amax(dim=0).unsqueeze(0)
            else:
                raise ValueError(f"Unsupported pooling mode: {mode}")

            head = self.heads[mode]
            l_ab = head_forward_logits(head, f_inter, f_aa, f_bb, f_ea, f_eb)
            l_ba = head_forward_logits(head, f_inter, f_bb, f_aa, f_eb, f_ea)
            mode_logits.append(0.5 * (l_ab + l_ba))

        return torch.stack(mode_logits, dim=0).mean(dim=0).squeeze(0)

    def trainable_state_dict(self) -> Dict[str, torch.Tensor]:
        """Save only lightweight LoRA adapters, tuned gates, and PPI heads (~15 MB)."""
        keep_keys = {name for name, p in self.named_parameters() if p.requires_grad}
        return {
            k: v.detach().cpu().clone()
            for k, v in self.state_dict().items()
            if k in keep_keys or k.startswith("heads.")
        }
