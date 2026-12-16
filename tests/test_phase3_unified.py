"""Unit, OOD-separation, symmetry, LoRA step-0, and end-to-end tests for Phase 3A."""

import math
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn


ROOT = Path(__file__).resolve().parent.parent


def _make_padded_batch(bsz: int = 4, la: int = 10, lb: int = 14, dim: int = 28, seed: int = 11):
    gen = torch.Generator().manual_seed(seed)
    x_a = torch.randn((bsz, la, dim), generator=gen)
    x_b = torch.randn((bsz, lb, dim), generator=gen)
    mask_a = torch.zeros((bsz, la), dtype=torch.bool)
    mask_b = torch.zeros((bsz, lb), dtype=torch.bool)
    for i in range(bsz):
        mask_a[i, : max(3, la - i * 2)] = True
        mask_b[i, : max(4, lb - i * 2)] = True
    x_a = x_a * mask_a.unsqueeze(-1).float()
    x_b = x_b * mask_b.unsqueeze(-1).float()
    return x_a, mask_a, x_b, mask_b


def test_protein_ood_estimator_zero_leakage_and_separation():
    from utils.ood import ProteinOODTrustEstimator

    rng = np.random.RandomState(42)
    # Cluster A: Arabidopsis-like manifold (high positive values on dims 0..7)
    feat_dict = {}
    ara_train = [f"AT_TR_{i}" for i in range(40)]
    ara_val = [f"AT_VAL_{i}" for i in range(16)]
    rice_ood = [f"OS_RICE_{i}" for i in range(16)]

    base_ara = np.zeros(16, dtype=np.float32)
    base_ara[:8] = 2.5
    base_rice = np.zeros(16, dtype=np.float32)
    base_rice[8:] = 2.5

    for p in ara_train + ara_val:
        v = base_ara + rng.normal(0.0, 0.3, size=(6, 16)).astype(np.float32)
        feat_dict[p] = torch.as_tensor(v, dtype=torch.float16)
    for p in rice_ood:
        v = base_rice + rng.normal(0.0, 0.3, size=(6, 16)).astype(np.float32)
        feat_dict[p] = torch.as_tensor(v, dtype=torch.float16)

    val_pairs = [
        (ara_val[i % len(ara_val)], ara_val[(i + 1) % len(ara_val)], i % 2)
        for i in range(20)
    ]
    rice_pairs = [
        (rice_ood[i % len(rice_ood)], rice_ood[(i + 1) % len(rice_ood)], i % 2)
        for i in range(20)
    ]

    est = ProteinOODTrustEstimator(k=5, gamma_min=0.20, kappa=1.5, val_quantile=0.85, gp_weight=0.0)
    est.fit_proteins(ara_train, feat_dict)
    est.calibrate_from_val(val_pairs, feat_dict)

    # Symmetry check
    d_ab = est.score_pairs([(ara_val[0], rice_ood[0], 1)], feat_dict)
    d_ba = est.score_pairs([(rice_ood[0], ara_val[0], 1)], feat_dict)
    assert np.allclose(d_ab, d_ba, atol=1e-6)

    d_val = est.score_pairs(val_pairs, feat_dict)
    d_rice = est.score_pairs(rice_pairs, feat_dict)
    g_val = est.compute_trust_gamma(d_val)
    g_rice = est.compute_trust_gamma(d_rice)

    assert float(d_rice.mean()) > float(d_val.mean()) + 0.3
    assert float(g_val.mean()) > 0.70
    assert float(g_rice.mean()) < 0.35


@pytest.mark.parametrize("anchor_mode", ["ood_gated", "bounded_residual", "feature_fusion_only"])
def test_unified_plant_ppi_symmetry_padding_fallback_and_modes(anchor_mode):
    from models import build_model, list_models

    assert "unified_plant_ppi" in list_models()
    model = build_model(
        "unified_plant_ppi",
        embed_dim=28,
        modality_dims=[16, 12],
        inter_dim=24,
        d_model=32,
        inter_hidden_dim=16,
        kernels=(3, 5, 7),
        num_motif_blocks=1,
        num_heads=4,
        head_dim=8,
        bilinear_rank=16,
        gp_input_dim=24,
        num_inducing=32,
        dropout=0.0,
        inter_dropout=0.0,
        anchor_mode=anchor_mode,
    )
    model.eval()
    model.set_prior_calibration(temp=1.2, bias=-0.3)
    model.set_unified_calibration(temp=0.9, bias=0.1)

    x_a, mask_a, x_b, mask_b = _make_padded_batch(bsz=4, la=10, lb=14, dim=28)
    inter_feat = torch.randn(4, 24)
    zs_logit = torch.tensor([1.5, -1.0, 0.5, -2.0])
    has_prior = torch.ones(4)
    gamma = torch.tensor([0.9, 0.25, 0.6, 0.2])

    out_ab = model(
        x_a, x_b, mask_a=mask_a, mask_b=mask_b,
        inter_feat=inter_feat, zs_logit=zs_logit, has_prior=has_prior, trust_gamma=gamma,
    )
    out_ba = model(
        x_b, x_a, mask_a=mask_b, mask_b=mask_a,
        inter_feat=inter_feat, zs_logit=zs_logit, has_prior=has_prior, trust_gamma=gamma,
    )
    assert out_ab.shape == (4,)
    assert torch.allclose(out_ab, out_ba, atol=1e-4)

    # Padding invariance
    x_a_noisy, x_b_noisy = x_a.clone(), x_b.clone()
    x_a_noisy[~mask_a] = 999.0
    x_b_noisy[~mask_b] = -999.0
    out_noisy = model(
        x_a_noisy, x_b_noisy, mask_a=mask_a, mask_b=mask_b,
        inter_feat=inter_feat, zs_logit=zs_logit, has_prior=has_prior, trust_gamma=gamma,
    )
    assert torch.allclose(out_ab, out_noisy, atol=1e-4)

    # Single-chain fallback when pair prior is omitted
    out_fallback = model(x_a, x_b, mask_a=mask_a, mask_b=mask_b)
    assert out_fallback.shape == (4,) and torch.isfinite(out_fallback).all()

    # Exact OOD boundary identities
    if anchor_mode == "ood_gated":
        aux_raw = model.forward_with_aux(
            x_a, x_b, mask_a=mask_a, mask_b=mask_b,
            inter_feat=inter_feat, zs_logit=zs_logit, has_prior=has_prior, trust_gamma=None,
        )
        z_u_cal = aux_raw["z_unified"] / 0.9 + 0.1
        z_zs_cal = zs_logit / 1.2 - 0.3

        out_g1 = model.apply_anchored_fusion(
            aux_raw["z_unified"], zs_logit, has_prior, torch.ones(4)
        )
        out_g0 = model.apply_anchored_fusion(
            aux_raw["z_unified"], zs_logit, has_prior, torch.zeros(4)
        )
        assert torch.allclose(out_g1, z_u_cal, atol=1e-5)
        assert torch.allclose(out_g0, z_zs_cal, atol=1e-5)


class _MockPPLMAttn(nn.Module):
    def __init__(self, embed_dim: int, num_heads: int):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        self.inter_attn_weight = nn.Parameter(torch.randn(num_heads))

    def forward(self, x, inter_chain_mask):
        # x: [T, B, E]
        t, b, e = x.shape
        q = self.q_proj(x).transpose(0, 1).view(b, t, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).transpose(0, 1).view(b, t, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).transpose(0, 1).view(b, t, self.num_heads, self.head_dim).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(self.head_dim)
        gate = torch.sigmoid(self.inter_attn_weight).view(1, self.num_heads, 1, 1)
        scores = scores + inter_chain_mask.view(1, 1, t, t) * gate
        attn = torch.softmax(scores, dim=-1)  # [B, H, T, T]
        ctx = torch.matmul(attn, v).transpose(1, 2).contiguous().view(b, t, e).transpose(0, 1)
        return self.out_proj(ctx), attn.transpose(0, 1)  # [H, B, T, T] matches PPLM transpose(1,0)


class _MockPPLMLayer(nn.Module):
    def __init__(self, embed_dim: int, num_heads: int):
        super().__init__()
        self.self_attn = _MockPPLMAttn(embed_dim, num_heads)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x, inter_chain_mask, self_attn_padding_mask=None, need_head_weights=True):
        h, attn = self.self_attn(self.norm(x), inter_chain_mask)
        return x + h, attn


class _MockPPLMBackbone(nn.Module):
    def __init__(self, num_layers: int = 4, embed_dim: int = 16, attention_heads: int = 4):
        super().__init__()
        self.num_layers = num_layers
        self.embed_dim = embed_dim
        self.attention_heads = attention_heads
        self.padding_idx = 0
        self.embed_scale = 1.0
        self.embed_tokens = nn.Embedding(32, embed_dim, padding_idx=0)
        self.layers = nn.ModuleList([_MockPPLMLayer(embed_dim, attention_heads) for _ in range(num_layers)])
        self.emb_layer_norm_after = nn.LayerNorm(embed_dim)


def test_pplm_lora_step0_equivalence_and_gradient_isolation():
    from models.pplm_lora import LoRALinear, PPLMLoRAModel

    # 1. Step-0 exact bit-equivalence for LoRALinear
    base = nn.Linear(16, 16)
    x = torch.randn(3, 16)
    out_orig = base(x)
    lora = LoRALinear(base, r=4, alpha=8.0, dropout=0.0)
    assert torch.allclose(out_orig, lora(x), atol=1e-6)

    # 2. Full PPLMLoRAModel gradient isolation + L2-SP anchor at step 0
    backbone = _MockPPLMBackbone(num_layers=4, embed_dim=16, attention_heads=4)
    model = PPLMLoRAModel(
        pplm_backbone=backbone,
        pooling_modes=("max", "mean"),
        top_k_layers=2,
        lora_r=4,
        lora_alpha=8.0,
        lora_dropout=0.0,
        tune_inter_attn_weight=True,
        l2_sp_weight=1e-2,
        use_grad_checkpoint=True,
    )
    assert model.freeze_until == 2
    assert model.compute_l2_sp_loss().item() == pytest.approx(0.0, abs=1e-7)

    # Token pair: <cls> 5 aa <eos> + <cls> 6 aa <eos> -> total 15
    la, lb = 5, 6
    tot = la + 2 + lb + 2
    tokens = torch.randint(1, 25, (1, tot))
    inter_mask = torch.ones((tot, tot))
    inter_mask[: la + 2, : la + 2] = 0
    inter_mask[la + 2 :, la + 2 :] = 0

    model.train()
    logit = model.forward_pair(tokens, inter_mask, la, lb)
    loss = nn.functional.binary_cross_entropy_with_logits(logit, torch.tensor(1.0)) + model.compute_l2_sp_loss()
    loss.backward()

    # Lower frozen layers [0, 1] must have zero grads
    for idx in range(2):
        for p in model.backbone.layers[idx].parameters():
            assert p.grad is None

    # Top layers [2, 3] base weights must have zero grads, while LoRA & inter_attn_weight have grads
    has_lora_grad = False
    has_gate_grad = False
    for idx in range(2, 4):
        attn = model.backbone.layers[idx].self_attn
        assert attn.q_proj.base.weight.grad is None
        if attn.q_proj.lora_b.grad is not None and torch.norm(attn.q_proj.lora_b.grad).item() > 0:
            has_lora_grad = True
        if attn.inter_attn_weight.grad is not None and torch.norm(attn.inter_attn_weight.grad).item() > 0:
            has_gate_grad = True
    assert has_lora_grad and has_gate_grad

    ckpt = model.trainable_state_dict()
    assert any("lora_a" in k for k in ckpt) and any(k.startswith("heads.") for k in ckpt)


def test_unified_train_single_fold_end_to_end():
    from scripts.train import predict_logits, train_single_fold
    from utils.splits import make_protein_disjoint_split

    rng = np.random.RandomState(2026)
    ara_prots = [f"AT{i}" for i in range(22)]
    rice_prots = [f"OS{i}" for i in range(8)]

    base_ara = np.zeros(20, dtype=np.float32)
    base_ara[:10] = 2.0
    base_rice = np.zeros(20, dtype=np.float32)
    base_rice[10:] = 2.0

    feat_dict = {}
    for idx, p in enumerate(ara_prots):
        v = base_ara + rng.normal(0.0, 0.35, size=(6 + (idx % 4), 20)).astype(np.float32)
        feat_dict[p] = torch.as_tensor(v, dtype=torch.float16)
    for idx, p in enumerate(rice_prots):
        v = base_rice + rng.normal(0.0, 0.35, size=(6 + (idx % 4), 20)).astype(np.float32)
        feat_dict[p] = torch.as_tensor(v, dtype=torch.float16)

    c1_pairs = []
    seen = set()
    for _ in range(350):
        if len(c1_pairs) >= 110:
            break
        a, b = rng.choice(ara_prots, size=2, replace=False)
        k = tuple(sorted((a, b)))
        if k in seen:
            continue
        seen.add(k)
        c1_pairs.append((a, b, 1 if rng.rand() < 0.3 else 0))

    rice_pairs = [(rice_prots[i % 8], rice_prots[(i + 1) % 8], i % 2) for i in range(12)]
    prior_map = {}
    for p1, p2, lbl in c1_pairs + rice_pairs:
        inter = torch.randn(24, dtype=torch.float16)
        zs = float(1.5 if lbl == 1 else -1.5)
        prior_map[f"{p1}-{p2}"] = (inter, zs)

    fold = make_protein_disjoint_split(c1_pairs, val_protein_fraction=0.25, seed=7)
    model_kwargs = {
        "embed_dim": 20,
        "modality_dims": [12, 8],
        "inter_dim": 24,
        "d_model": 24,
        "inter_hidden_dim": 16,
        "kernels": [3, 5, 7],
        "num_motif_blocks": 1,
        "num_heads": 4,
        "head_dim": 8,
        "bilinear_rank": 16,
        "gp_input_dim": 16,
        "num_inducing": 32,
        "dropout": 0.0,
        "inter_dropout": 0.1,
        "anchor_mode": "ood_gated",
    }
    train_cfg = {
        "epochs": 2,
        "batch_size": 16,
        "lr": 1e-3,
        "weight_decay": 1e-4,
        "patience": 0,
        "warmup_epochs": 1,
        "grad_clip": 1.0,
        "symmetric_eval": False,
        "modality_dropout": 0.1,
        "calibrate_temperature": True,
        "amp_dtype": "fp32",
        "ood": {"k": 5, "gamma_min": 0.2, "kappa": 1.5, "val_quantile": 0.85, "gp_weight": 0.2},
        "loss": {"name": "bce_ranking", "lambda_rank": 0.5, "margin": 1.0},
    }

    model, temp, bias, diag, ood_est = train_single_fold(
        fold_idx=0,
        fold=fold,
        feature_dict=feat_dict,
        modality_dims=[12, 8],
        input_mode="unified",
        model_name="unified_plant_ppi",
        model_kwargs=model_kwargs,
        train_cfg=train_cfg,
        device=torch.device("cpu"),
        prior_map=prior_map,
        inter_dim=24,
    )
    assert ood_est is not None and ood_est.is_calibrated
    assert temp == 1.0 and bias == 0.0

    ara_det = predict_logits(
        model, fold["val_c2_pairs"], feat_dict, torch.device("cpu"),
        input_mode="unified", symmetric=False, prior_map=prior_map, inter_dim=24,
        ood_estimator=ood_est, return_details=True,
    )
    rice_det = predict_logits(
        model, rice_pairs, feat_dict, torch.device("cpu"),
        input_mode="unified", symmetric=False, prior_map=prior_map, inter_dim=24,
        ood_estimator=ood_est, return_details=True,
    )
    assert ara_det["trust_gamma_mean"] > rice_det["trust_gamma_mean"] + 0.25
    assert rice_det["ood_dist_mean"] > ara_det["ood_dist_mean"] + 0.25


def test_phylogeny_aware_centered_ood_gate():
    """Verify Priority 1 modality slicing (excluding 3Di), C1 centering, and sharpened gamma."""
    from utils.ood import ProteinOODTrustEstimator

    rng = np.random.RandomState(77)
    # 3 modalities: [16 ESM-2, 16 ESM-C, 16 ProstT5 3Di]
    # Shared strong anisotropic cone across all proteins + conserved 3Di channel (last 16 dims)
    shared_cone = np.full(48, 8.0, dtype=np.float32)
    ara_seq = np.concatenate([np.ones(16), -np.ones(16)]).astype(np.float32) * 0.6
    rice_seq = np.concatenate([-np.ones(16), np.ones(16)]).astype(np.float32) * 0.6
    conserved_3di = np.linspace(-1.0, 1.0, 16, dtype=np.float32) * 3.0

    feats = {}
    train_prots = [f"AT_TR_{i}" for i in range(40)]
    val_prots = [f"AT_VAL_{i}" for i in range(20)]
    rice_prots = [f"OS_{i}" for i in range(20)]

    for p in train_prots + val_prots:
        seq_part = ara_seq + rng.normal(0.0, 0.25, size=32).astype(np.float32)
        struc_part = conserved_3di + rng.normal(0.0, 0.15, size=16).astype(np.float32)
        feats[p] = torch.as_tensor(shared_cone + np.concatenate([seq_part, struc_part]))
    for p in rice_prots:
        seq_part = rice_seq + rng.normal(0.0, 0.25, size=32).astype(np.float32)
        struc_part = conserved_3di + rng.normal(0.0, 0.15, size=16).astype(np.float32)
        feats[p] = torch.as_tensor(shared_cone + np.concatenate([seq_part, struc_part]))

    val_pairs = [(val_prots[i], val_prots[(i + 1) % len(val_prots)], 0) for i in range(len(val_prots))]
    rice_pairs = [(rice_prots[i], rice_prots[(i + 1) % len(rice_prots)], 0) for i in range(len(rice_prots))]

    # Baseline (uncentered, includes 3Di, flat gate)
    est_base = ProteinOODTrustEstimator(k=15, gamma_min=0.20, kappa=1.5, val_quantile=0.85, gp_weight=0.0)
    est_base.fit_proteins(train_prots, feats)
    est_base.calibrate_from_val(val_pairs, feats)
    g_val_base = est_base.compute_trust_gamma(est_base.score_pairs(val_pairs, feats)).mean()
    g_rice_base = est_base.compute_trust_gamma(est_base.score_pairs(rice_pairs, feats)).mean()

    # Priority 1 (C1-standardized L2, ESM-only excluding last 3Di modality, k=3, sharpened q95/kappa=3.5)
    est_p1 = ProteinOODTrustEstimator(
        k=3,
        gamma_min=0.15,
        kappa=3.5,
        val_quantile=0.95,
        gp_weight=0.0,
        distance_metric="standardized_l2",
        pair_agg="max",
        modality_dims=[16, 16, 16],
        exclude_last_modality=True,
    )
    est_p1.fit_proteins(train_prots, feats)
    assert est_p1.ood_dim == 32  # excluded trailing 16-d 3Di modality
    est_p1.calibrate_from_val(val_pairs, feats)

    d_val_p1 = est_p1.score_pairs(val_pairs, feats)
    d_rice_p1 = est_p1.score_pairs(rice_pairs, feats)
    g_val_p1 = est_p1.compute_trust_gamma(d_val_p1).mean()
    g_rice_p1 = est_p1.compute_trust_gamma(d_rice_p1).mean()

    # Priority 1 must keep in-distribution Arabidopsis high (>0.90) AND push Rice low (<0.25)
    assert g_val_p1 > 0.90, f"Expected Arabidopsis gamma > 0.90, got {g_val_p1:.3f}"
    assert g_rice_p1 < 0.25, f"Expected Rice gamma < 0.25, got {g_rice_p1:.3f}"
    assert (g_val_p1 - g_rice_p1) > (g_val_base - g_rice_base)

