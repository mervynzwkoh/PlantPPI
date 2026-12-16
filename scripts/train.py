#!/usr/bin/env python3
"""
Generic Training & Benchmark Runner for New PlantPPI Architectures.

Trains any model registered in `models/` (`@register_model`) on DeepAraPPI or
ESMAraPPI using a YAML dataset config and YAML model config, saving all
artifacts cleanly to `runs/<exp_name>/`.

Supports:
  - Tier 1: Single or multi-PLM pooled `.pkl` caches (`--embeddings`, `--rice_embeddings`)
  - Tier 2: Single or multi-PLM residue/segment `.h5` caches (`--residue_h5`, `--rice_residue_h5`)
  - Tier 3: Unified Dual-Pathway models combining residue `.h5` + PPLM pair-prior `.h5`
            (`--pair_prior_h5`) with C1-only unsupervised OOD trust gating (`utils/ood.py`)
  - Protein-disjoint C2/C3-proxy internal validation & K-fold CV exclusively inside `c1_train`
  - Pluggable imbalanced/debiased/auxiliary loss functions (`utils/losses.py`)
  - Automatic SNGP Laplace precision/covariance fitting (`fit_gp_covariance`) on best weights
  - Post-hoc Platt calibration (`logit / T + b`) fitted strictly on C1 validation logits
  - Node-degree shortcutting & OOD trust diagnostics in `metrics.json`
"""

import argparse
import math
import os
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from torch.utils.data import DataLoader

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from models import build_model, list_models  # noqa: E402
from utils.data import (  # noqa: E402
    MultiFeaturePairDataset,
    PairEmbeddingDataset,
    ResidueRAMPairDataset,
    UnifiedPairDataset,
    collate_residue_pairs,
    collate_unified_pairs,
    load_dataset_suite,
    load_pair_prior_h5,
    load_residue_h5_store,
    lookup_pair_prior,
    merge_multi_embeddings,
)
from utils.losses import build_loss  # noqa: E402
from utils.metrics import compute_metrics  # noqa: E402
from utils.ood import ProteinOODTrustEstimator  # noqa: E402
from utils.runs import (  # noqa: E402
    create_run_dir,
    save_config,
    save_metrics,
    save_predictions,
)
from utils.splits import (  # noqa: E402
    compute_degree_shortcut_spearman,
    compute_training_degree_stats,
    make_protein_disjoint_folds,
    make_protein_disjoint_split,
)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _flatten_path_args(raw_args: Optional[Sequence[str]]) -> List[str]:
    if not raw_args:
        return []
    paths: List[str] = []
    for item in raw_args:
        for part in str(item).split(","):
            part = part.strip()
            if part:
                paths.append(part)
    return paths


def filter_covered_pairs(
    pairs: List[Tuple[str, str, int]],
    feature_dict: Dict[str, torch.Tensor],
    split_name: str,
) -> List[Tuple[str, str, int]]:
    kept = [
        (p1, p2, lbl)
        for p1, p2, lbl in pairs
        if p1 in feature_dict and p2 in feature_dict
    ]
    dropped = len(pairs) - len(kept)
    if dropped > 0:
        print(f"  WARNING: Dropped {dropped} pairs missing features in {split_name}")
    return kept


def _safe_auprc(y_true: np.ndarray, scores: np.ndarray) -> Optional[float]:
    if len(y_true) == 0 or len(np.unique(y_true)) < 2:
        return None
    return float(average_precision_score(y_true, scores))


def _build_dataloader(
    pairs: List[Tuple[str, str, int]],
    feature_dict: Dict[str, torch.Tensor],
    input_mode: str,
    batch_size: int,
    shuffle: bool,
    modality_dims: Optional[List[int]] = None,
    random_swap: bool = False,
    modality_dropout: float = 0.0,
    prior_map: Optional[Dict[str, Tuple[torch.Tensor, float]]] = None,
    inter_dim: int = 1320,
) -> DataLoader:
    if input_mode == "unified":
        ds = UnifiedPairDataset(
            pairs,
            feature_dict,
            prior_map=prior_map,
            inter_dim=inter_dim,
            modality_dims=modality_dims,
            random_swap=random_swap,
            modality_dropout=modality_dropout,
        )
        return DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=0,
            collate_fn=collate_unified_pairs,
        )

    if input_mode == "residue":
        ds = ResidueRAMPairDataset(
            pairs,
            feature_dict,
            modality_dims=modality_dims,
            random_swap=random_swap,
            modality_dropout=modality_dropout,
        )
        return DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=0,
            collate_fn=collate_residue_pairs,
        )

    if random_swap or modality_dropout > 0.0:
        ds = MultiFeaturePairDataset(
            pairs,
            feature_dict,
            modality_dims=modality_dims,
            random_swap=random_swap,
            modality_dropout=modality_dropout,
        )
    else:
        ds = PairEmbeddingDataset(pairs, feature_dict, random_swap=False)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=0)


@torch.no_grad()
def predict_logits(
    model: nn.Module,
    pairs: List[Tuple[str, str, int]],
    feature_dict: Dict[str, torch.Tensor],
    device: torch.device,
    input_mode: str = "pooled",
    batch_size: int = 512,
    symmetric: bool = True,
    amp_dtype: Optional[torch.dtype] = None,
    prior_map: Optional[Dict[str, Tuple[torch.Tensor, float]]] = None,
    inter_dim: int = 1320,
    ood_estimator: Optional[ProteinOODTrustEstimator] = None,
    return_details: bool = False,
):
    """Predict raw logits (and optional GP uncertainty / OOD trust diagnostics) for pairs."""
    model.eval()
    if not pairs:
        empty = np.array([], dtype=np.float32)
        if return_details:
            return {
                "logits": empty,
                "z_unified": empty,
                "gp_vars": None,
                "gp_var_mean": None,
                "ood_dist_mean": None,
                "trust_gamma_mean": None,
            }
        return empty, None

    eval_bs = min(batch_size, 256) if input_mode in ("residue", "unified") else batch_size
    loader = _build_dataloader(
        pairs,
        feature_dict,
        input_mode=input_mode,
        batch_size=eval_bs,
        shuffle=False,
        prior_map=prior_map,
        inter_dim=inter_dim,
    )
    use_amp = device.type == "cuda" and amp_dtype is not None

    out_logits = []
    out_z_unified = []
    out_zs_logits = []
    out_has_prior = []
    gp_vars_list = []

    for batch in loader:
        if input_mode == "unified":
            x_a, mask_a, x_b, mask_b, inter_feat, zs_logit, has_prior, _ = batch
            x_a, mask_a = x_a.to(device), mask_a.to(device)
            x_b, mask_b = x_b.to(device), mask_b.to(device)
            inter_feat = inter_feat.to(device)
            zs_logit = zs_logit.to(device)
            has_prior = has_prior.to(device)
            kw_ab = {
                "mask_a": mask_a,
                "mask_b": mask_b,
                "inter_feat": inter_feat,
                "zs_logit": zs_logit,
                "has_prior": has_prior,
                "trust_gamma": None,
            }
            kw_ba = {
                "mask_a": mask_b,
                "mask_b": mask_a,
                "inter_feat": inter_feat,
                "zs_logit": zs_logit,
                "has_prior": has_prior,
                "trust_gamma": None,
            }
            out_zs_logits.append(zs_logit.detach().cpu().float().numpy())
            out_has_prior.append(has_prior.detach().cpu().float().numpy())
        elif input_mode == "residue":
            x_a, mask_a, x_b, mask_b, _ = batch
            x_a, mask_a = x_a.to(device), mask_a.to(device)
            x_b, mask_b = x_b.to(device), mask_b.to(device)
            kw_ab = {"mask_a": mask_a, "mask_b": mask_b}
            kw_ba = {"mask_a": mask_b, "mask_b": mask_a}
        else:
            x_a, x_b, _ = batch
            x_a, x_b = x_a.to(device), x_b.to(device)
            kw_ab, kw_ba = {}, {}

        if use_amp and amp_dtype is not None:
            with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
                aux_ab = model.forward_with_aux(x_a, x_b, **kw_ab)
                l_ab = aux_ab["logits"].reshape(-1)
                if symmetric:
                    l_ba = model(x_b, x_a, **kw_ba).reshape(-1)
                    logits = 0.5 * (l_ab + l_ba)
                else:
                    logits = l_ab
        else:
            aux_ab = model.forward_with_aux(x_a, x_b, **kw_ab)
            l_ab = aux_ab["logits"].reshape(-1)
            if symmetric:
                l_ba = model(x_b, x_a, **kw_ba).reshape(-1)
                logits = 0.5 * (l_ab + l_ba)
            else:
                logits = l_ab

        out_logits.append(logits.detach().cpu().float().numpy())
        if isinstance(aux_ab, dict) and "z_unified" in aux_ab:
            out_z_unified.append(aux_ab["z_unified"].detach().cpu().float().numpy().reshape(-1))
        if isinstance(aux_ab, dict) and "gp_variance" in aux_ab:
            gp_vars_list.append(aux_ab["gp_variance"].detach().cpu().float().numpy().reshape(-1))

    all_logits = np.concatenate(out_logits, axis=0)
    all_gp_vars = np.concatenate(gp_vars_list, axis=0) if gp_vars_list else None
    mean_var = float(np.mean(all_gp_vars)) if all_gp_vars is not None else None
    all_z_unified = np.concatenate(out_z_unified, axis=0) if out_z_unified else all_logits

    ood_dist_mean = None
    trust_gamma_mean = None

    # Apply unsupervised C1-calibrated OOD-gated fusion for UnifiedPlantPPI
    if (
        input_mode == "unified"
        and ood_estimator is not None
        and ood_estimator.is_calibrated
        and hasattr(model, "apply_anchored_fusion")
        and getattr(model, "anchor_mode", "") == "ood_gated"
        and out_zs_logits
    ):
        pair_dists = ood_estimator.score_pairs(pairs, feature_dict, device=device)
        gammas = ood_estimator.compute_trust_gamma(pair_dists, gp_vars=all_gp_vars)
        ood_dist_mean = float(np.mean(pair_dists))
        trust_gamma_mean = float(np.mean(gammas))

        z_u_t = torch.as_tensor(all_z_unified, dtype=torch.float32, device=device)
        zs_t = torch.as_tensor(np.concatenate(out_zs_logits, axis=0), dtype=torch.float32, device=device)
        hp_t = torch.as_tensor(np.concatenate(out_has_prior, axis=0), dtype=torch.float32, device=device)
        g_t = torch.as_tensor(gammas, dtype=torch.float32, device=device)
        fused = model.apply_anchored_fusion(
            z_unified=z_u_t, zs_logit=zs_t, has_prior=hp_t, trust_gamma=g_t
        )
        all_logits = fused.detach().cpu().float().numpy()

    if return_details:
        return {
            "logits": all_logits,
            "z_unified": all_z_unified,
            "gp_vars": all_gp_vars,
            "gp_var_mean": mean_var,
            "ood_dist_mean": ood_dist_mean,
            "trust_gamma_mean": trust_gamma_mean,
        }
    return all_logits, mean_var


def logits_to_proba(
    logits: np.ndarray, temperature: float = 1.0, bias: float = 0.0
) -> np.ndarray:
    scaled = np.clip(
        logits / max(1e-4, float(temperature)) + float(bias), -50.0, 50.0
    )
    return (1.0 / (1.0 + np.exp(-scaled))).astype(np.float32)


def fit_platt_calibration(
    val_logits: np.ndarray, val_labels: np.ndarray
) -> Tuple[float, float]:
    """
    Fit post-hoc Platt calibration `(temperature, bias)` strictly on C1 validation logits.

    Applies monotonic affine scaling `logit / T + b` (`T > 0`), leaving AUPRC/AUROC
    unchanged while correcting threshold-0.5 bias shifts (e.g. under pairwise ranking loss).
    """
    if len(val_logits) < 10 or len(np.unique(val_labels)) < 2:
        return 1.0, 0.0
    logits_t = torch.as_tensor(val_logits, dtype=torch.float32)
    labels_t = torch.as_tensor(val_labels, dtype=torch.float32)
    log_temp = nn.Parameter(torch.zeros(1))
    bias = nn.Parameter(torch.zeros(1))
    optimizer = torch.optim.LBFGS([log_temp, bias], lr=0.1, max_iter=60)

    def _closure():
        optimizer.zero_grad()
        temp = torch.exp(log_temp).clamp(0.05, 10.0)
        b = bias.clamp(-5.0, 5.0)
        loss = F.binary_cross_entropy_with_logits(logits_t / temp + b, labels_t)
        loss.backward()
        return loss

    optimizer.step(_closure)
    return (
        float(torch.exp(log_temp).clamp(0.05, 10.0).item()),
        float(bias.clamp(-5.0, 5.0).item()),
    )


def fit_temperature(val_logits: np.ndarray, val_labels: np.ndarray) -> float:
    """Backward-compatible helper returning calibrated temperature scalar."""
    temp, _ = fit_platt_calibration(val_logits, val_labels)
    return temp


def _resolve_model_kwargs(
    raw_kwargs: Dict[str, Any],
    total_embed_dim: int,
    modality_dims: List[int],
    inter_dim: Optional[int] = None,
) -> Dict[str, Any]:
    resolved = dict(raw_kwargs)
    if str(resolved.get("embed_dim", "")).lower() == "auto":
        resolved["embed_dim"] = int(total_embed_dim)
    if str(resolved.get("modality_dims", "")).lower() == "auto":
        resolved["modality_dims"] = list(modality_dims)
    if inter_dim is not None and "inter_dim" in resolved:
        if str(resolved["inter_dim"]).lower() == "auto" or inter_dim > 0:
            resolved["inter_dim"] = int(inter_dim)
    return resolved


def _build_internal_splits(
    c1_all: List[Tuple[str, str, int]],
    val_split_mode: str,
    val_fraction: float,
    n_folds: int,
    seed: int,
) -> List[Dict[str, Any]]:
    """Build 1 or K strictly C1-internal train/val splits."""
    mode = val_split_mode.lower()
    if mode == "protein_disjoint":
        if n_folds > 1:
            raw_folds = make_protein_disjoint_folds(c1_all, n_folds=n_folds, seed=seed)
        else:
            raw_folds = [
                make_protein_disjoint_split(
                    c1_all, val_protein_fraction=val_fraction, seed=seed
                )
            ]
        usable = []
        for fold in raw_folds:
            val_combined = fold["val_c2_pairs"] + fold["val_c3_pairs"]
            y_val = np.array([lbl for _, _, lbl in val_combined])
            if len(fold["train_pairs"]) >= 2 and len(np.unique(y_val)) == 2:
                usable.append(fold)
        if len(usable) == len(raw_folds):
            return usable
        print(
            "  WARNING: protein_disjoint split lacked both classes in val (tiny dataset); "
            "falling back to stratified random_pair split."
        )

    c1_labels = np.array([lbl for _, _, lbl in c1_all])
    if n_folds > 1:
        splitter = StratifiedKFold(
            n_splits=n_folds, shuffle=True, random_state=seed
        ).split(np.zeros(len(c1_labels)), c1_labels)
    else:
        splitter = StratifiedShuffleSplit(
            n_splits=1, test_size=val_fraction, random_state=seed
        ).split(np.zeros(len(c1_labels)), c1_labels)
    folds = []
    for train_idx, val_idx in splitter:
        folds.append(
            {
                "train_pairs": [c1_all[i] for i in train_idx],
                "val_c2_pairs": [c1_all[i] for i in val_idx],
                "val_c3_pairs": [],
            }
        )
    return folds


def _make_lr_scheduler(
    optimizer: torch.optim.Optimizer, epochs: int, warmup_epochs: int
):
    if warmup_epochs <= 0 and epochs <= 1:
        return None

    def lr_lambda(ep_idx: int) -> float:
        if warmup_epochs > 0 and ep_idx < warmup_epochs:
            return float(ep_idx + 1) / float(max(1, warmup_epochs))
        denom = max(1, epochs - warmup_epochs)
        progress = float(ep_idx - warmup_epochs) / float(denom)
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress))))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def train_single_fold(
    fold_idx: int,
    fold: Dict[str, Any],
    feature_dict: Dict[str, torch.Tensor],
    modality_dims: List[int],
    input_mode: str,
    model_name: str,
    model_kwargs: Dict[str, Any],
    train_cfg: Dict[str, Any],
    device: torch.device,
    prior_map: Optional[Dict[str, Tuple[torch.Tensor, float]]] = None,
    inter_dim: int = 1320,
) -> Tuple[nn.Module, float, float, Dict[str, float], Optional[ProteinOODTrustEstimator]]:
    epochs = int(train_cfg["epochs"])
    batch_size = int(train_cfg["batch_size"])
    lr = float(train_cfg["lr"])
    weight_decay = float(train_cfg["weight_decay"])
    patience = int(train_cfg["patience"])
    warmup_epochs = int(train_cfg["warmup_epochs"])
    grad_clip = float(train_cfg["grad_clip"])
    symmetric_eval = bool(train_cfg["symmetric_eval"])
    modality_dropout = float(train_cfg["modality_dropout"])
    calibrate_temp = bool(train_cfg["calibrate_temperature"])
    amp_dtype_str = str(train_cfg.get("amp_dtype", "fp32")).lower()
    use_amp = device.type == "cuda" and amp_dtype_str in ("bf16", "fp16")
    amp_dtype = (
        torch.bfloat16
        if amp_dtype_str == "bf16"
        else (torch.float16 if amp_dtype_str == "fp16" else None)
    )

    train_pairs = fold["train_pairs"]
    val_c2_pairs = fold["val_c2_pairs"]
    val_c3_pairs = fold["val_c3_pairs"]
    val_all_pairs = val_c2_pairs + val_c3_pairs

    print(
        f"[Fold {fold_idx}] train={len(train_pairs):,} | "
        f"val_c2={len(val_c2_pairs):,} | val_c3={len(val_c3_pairs):,}"
    )

    train_loader = _build_dataloader(
        train_pairs,
        feature_dict,
        input_mode=input_mode,
        batch_size=batch_size,
        shuffle=True,
        modality_dims=modality_dims,
        random_swap=True,
        modality_dropout=modality_dropout,
        prior_map=prior_map,
        inter_dim=inter_dim,
    )

    model = build_model(model_name, **model_kwargs).to(device)

    # Strictly C1-val Platt alignment for frozen zero-shot prior logits (before training)
    if (
        input_mode == "unified"
        and prior_map is not None
        and hasattr(model, "set_prior_calibration")
        and val_all_pairs
    ):
        val_zs, val_zs_y = [], []
        for p1, p2, lbl in val_all_pairs:
            hit = lookup_pair_prior(prior_map, p1, p2)
            if hit is not None:
                val_zs.append(float(hit[1]))
                val_zs_y.append(int(lbl))
        if len(val_zs) >= 10:
            zs_t, zs_b = fit_platt_calibration(
                np.asarray(val_zs, dtype=np.float32),
                np.asarray(val_zs_y, dtype=int),
            )
            model.set_prior_calibration(zs_t, zs_b)
            print(
                f"  [Fold {fold_idx}] Aligned zero-shot prior on C1 val: "
                f"T_zs = {zs_t:.4f}, b_zs = {zs_b:+.4f}"
            )

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = _make_lr_scheduler(optimizer, epochs, warmup_epochs)
    criterion = build_loss(train_cfg.get("loss"))

    best_val_score = -1.0
    best_state = None
    best_val_diag: Dict[str, float] = {}
    no_improve = 0

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for batch in train_loader:
            if input_mode == "unified":
                x_a, mask_a, x_b, mask_b, inter_feat, zs_logit, has_prior, y = batch
                x_a, mask_a = x_a.to(device), mask_a.to(device)
                x_b, mask_b = x_b.to(device), mask_b.to(device)
                inter_feat = inter_feat.to(device)
                zs_logit = zs_logit.to(device)
                has_prior = has_prior.to(device)
                y = y.to(device).float()
                fwd_kw = {
                    "mask_a": mask_a,
                    "mask_b": mask_b,
                    "inter_feat": inter_feat,
                    "zs_logit": zs_logit,
                    "has_prior": has_prior,
                    "trust_gamma": None,
                }
            elif input_mode == "residue":
                x_a, mask_a, x_b, mask_b, y = batch
                x_a, mask_a = x_a.to(device), mask_a.to(device)
                x_b, mask_b = x_b.to(device), mask_b.to(device)
                y = y.to(device).float()
                fwd_kw = {"mask_a": mask_a, "mask_b": mask_b}
            else:
                x_a, x_b, y = batch
                x_a, x_b = x_a.to(device), x_b.to(device)
                y = y.to(device).float()
                fwd_kw = {}

            optimizer.zero_grad()
            if use_amp and amp_dtype is not None:
                with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
                    out = model.forward_with_aux(x_a, x_b, **fwd_kw)
                    loss = criterion(out, y)
            else:
                out = model.forward_with_aux(x_a, x_b, **fwd_kw)
                loss = criterion(out, y)

            loss.backward()
            if grad_clip > 0.0:
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
            optimizer.step()
            running_loss += float(loss.item()) * len(y)

        if scheduler is not None:
            scheduler.step()

        c2_logits, _ = predict_logits(
            model,
            val_c2_pairs,
            feature_dict,
            device,
            input_mode=input_mode,
            symmetric=symmetric_eval,
            amp_dtype=amp_dtype,
            prior_map=prior_map,
            inter_dim=inter_dim,
        )
        c2_y = np.array([lbl for _, _, lbl in val_c2_pairs], dtype=int)
        c2_auprc = _safe_auprc(c2_y, logits_to_proba(c2_logits))

        c3_logits, _ = predict_logits(
            model,
            val_c3_pairs,
            feature_dict,
            device,
            input_mode=input_mode,
            symmetric=symmetric_eval,
            amp_dtype=amp_dtype,
            prior_map=prior_map,
            inter_dim=inter_dim,
        )
        c3_y = np.array([lbl for _, _, lbl in val_c3_pairs], dtype=int)
        c3_auprc = _safe_auprc(c3_y, logits_to_proba(c3_logits))

        if c2_auprc is not None and c3_auprc is not None:
            val_score = 0.5 * c2_auprc + 0.5 * c3_auprc
        elif c2_auprc is not None:
            val_score = c2_auprc
        elif c3_auprc is not None:
            val_score = c3_auprc
        else:
            all_logits = np.concatenate([c2_logits, c3_logits], axis=0)
            all_y = np.concatenate([c2_y, c3_y], axis=0)
            val_score = _safe_auprc(all_y, logits_to_proba(all_logits)) or 0.0

        if val_score > best_val_score:
            best_val_score = val_score
            best_state = {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            }
            best_val_diag = {
                "val_selection_auprc": float(val_score),
                "val_c2_auprc": float(c2_auprc) if c2_auprc is not None else float("nan"),
                "val_c3_auprc": float(c3_auprc) if c3_auprc is not None else float("nan"),
                "best_epoch": float(epoch),
            }
            no_improve = 0
        else:
            no_improve += 1

        c3_str = f" | Val C3: {c3_auprc:.4f}" if c3_auprc is not None else ""
        c2_str = f" | Val C2: {c2_auprc:.4f}" if c2_auprc is not None else ""
        print(
            f"  Epoch {epoch:02d}/{epochs:02d} | Loss: {running_loss / max(1, len(train_pairs)):.5f}"
            f"{c2_str}{c3_str} | Sel: {val_score:.4f} (Best: {best_val_score:.4f})"
        )
        if patience > 0 and no_improve >= patience:
            print(f"  Early stopping at epoch {epoch} (patience={patience})")
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    # Fit exact SNGP Laplace precision/covariance on best checkpoint before calibration
    if hasattr(model, "fit_gp_covariance"):
        gp_loader = _build_dataloader(
            train_pairs,
            feature_dict,
            input_mode=input_mode,
            batch_size=min(batch_size, 256),
            shuffle=False,
            prior_map=prior_map,
            inter_dim=inter_dim,
        )
        model.fit_gp_covariance(gp_loader, device)
        print(f"  [Fold {fold_idx}] Fitted SNGP Laplace covariance matrix on training fold")

    # Fit C1-only unsupervised OOD trust estimator for unified models
    ood_estimator: Optional[ProteinOODTrustEstimator] = None
    if input_mode == "unified" and getattr(model, "anchor_mode", "") == "ood_gated":
        ood_cfg = dict(train_cfg.get("ood") or {})
        ood_estimator = ProteinOODTrustEstimator(
            k=int(ood_cfg.get("k", 15)),
            gamma_min=float(ood_cfg.get("gamma_min", 0.20)),
            kappa=float(ood_cfg.get("kappa", 1.5)),
            val_quantile=float(ood_cfg.get("val_quantile", 0.85)),
            gp_weight=float(ood_cfg.get("gp_weight", 0.35)),
            distance_metric=str(ood_cfg.get("distance_metric", "cosine")),
            pair_agg=str(ood_cfg.get("pair_agg", "max")),
            modality_dims=modality_dims,
            ood_modality_indices=ood_cfg.get("ood_modality_indices"),
            exclude_last_modality=bool(ood_cfg.get("exclude_last_modality", False)),
        )
        train_prots = sorted({p1 for p1, _, _ in train_pairs} | {p2 for _, p2, _ in train_pairs})
        ood_estimator.fit_proteins(train_prots, feature_dict)

        ood_calib_pairs = val_c3_pairs if len(val_c3_pairs) >= 20 else val_all_pairs
        val_det = predict_logits(
            model,
            ood_calib_pairs,
            feature_dict,
            device,
            input_mode=input_mode,
            symmetric=symmetric_eval,
            amp_dtype=amp_dtype,
            prior_map=prior_map,
            inter_dim=inter_dim,
            return_details=True,
        )
        ood_state = ood_estimator.calibrate_from_val(
            ood_calib_pairs,
            feature_dict,
            val_gp_vars=val_det["gp_vars"],
            device=device,
        )
        print(
            f"  [Fold {fold_idx}] Calibrated C1-only OOD trust gate: "
            f"metric={ood_estimator.distance_metric}, ood_dim={int(ood_state['ood_dim'])}, "
            f"k={int(ood_state['k'])}, emb_mean={ood_state['emb_mean']:.4f}, "
            f"use_gp={bool(ood_state['use_gp'])}, tau_c1={ood_state['tau_c1']:.4f}"
        )

    temperature, cal_bias = 1.0, 0.0
    if calibrate_temp and val_all_pairs:
        val_det = predict_logits(
            model,
            val_all_pairs,
            feature_dict,
            device,
            input_mode=input_mode,
            symmetric=symmetric_eval,
            amp_dtype=amp_dtype,
            prior_map=prior_map,
            inter_dim=inter_dim,
            return_details=True,
        )
        val_y = np.array([lbl for _, _, lbl in val_all_pairs], dtype=int)
        if input_mode == "unified" and getattr(model, "anchor_mode", "") == "ood_gated" and hasattr(model, "set_unified_calibration"):
            u_t, u_b = fit_platt_calibration(val_det["z_unified"], val_y)
            model.set_unified_calibration(u_t, u_b)
            print(
                f"  [Fold {fold_idx}] Calibrated unified head log-odds on C1 val: "
                f"T_u = {u_t:.4f}, b_u = {u_b:+.4f}"
            )
            best_val_diag["temperature"] = float(u_t)
            best_val_diag["calibration_bias"] = float(u_b)
            return model, 1.0, 0.0, best_val_diag, ood_estimator
        else:
            temperature, cal_bias = fit_platt_calibration(val_det["logits"], val_y)
            print(
                f"  [Fold {fold_idx}] Calibrated post-hoc Platt scaling: "
                f"T = {temperature:.4f}, b = {cal_bias:+.4f}"
            )

    best_val_diag["temperature"] = float(temperature)
    best_val_diag["calibration_bias"] = float(cal_bias)
    return model, temperature, cal_bias, best_val_diag, ood_estimator


def main() -> None:
    parser = argparse.ArgumentParser(
        description=f"Train a PlantPPI model (available: {list_models()})"
    )
    parser.add_argument("--dataset", required=True, help="Dataset YAML config or suite name")
    parser.add_argument("--model", required=True, help="Model YAML config path")
    parser.add_argument(
        "--embeddings",
        default=None,
        nargs="+",
        help="One or more pooled protein embedding .pkl paths (space or comma separated)",
    )
    parser.add_argument(
        "--rice_embeddings",
        default=None,
        nargs="+",
        help="Optional pooled Rice embedding .pkl paths aligned 1-to-1 with --embeddings",
    )
    parser.add_argument(
        "--residue_h5",
        default=None,
        nargs="+",
        help="One or more residue/segment HDF5 caches (space or comma separated)",
    )
    parser.add_argument(
        "--rice_residue_h5",
        default=None,
        nargs="+",
        help="Optional Rice residue/segment HDF5 caches aligned 1-to-1 with --residue_h5",
    )
    parser.add_argument(
        "--pair_prior_h5",
        default=None,
        nargs="+",
        help="One or more compact PPLM pair-prior HDF5 caches for unified_plant_ppi",
    )
    parser.add_argument(
        "--anchor_mode",
        default=None,
        choices=["ood_gated", "bounded_residual", "feature_fusion_only"],
        help="Override model anchor_mode for unified_plant_ppi ablations",
    )
    parser.add_argument(
        "--max_tokens",
        type=int,
        default=None,
        help="Optional cap on token length loaded from residue HDF5 caches",
    )
    parser.add_argument(
        "--stats",
        default=None,
        nargs="+",
        help="Optional stat keys for dict-valued .pkl caches (e.g., mean max)",
    )
    parser.add_argument("--exp_name", required=True, help="Experiment name under runs/")
    parser.add_argument("--output_root", default="runs", help="Base directory for runs")
    parser.add_argument("--epochs", type=int, default=None, help="Override config epochs")
    parser.add_argument("--batch_size", type=int, default=None, help="Override config batch_size")
    parser.add_argument("--lr", type=float, default=None, help="Override config lr")
    parser.add_argument("--seed", type=int, default=None, help="Override config seed")
    parser.add_argument(
        "--val_split_mode",
        default=None,
        choices=["protein_disjoint", "random_pair"],
        help="Override config val_split_mode",
    )
    parser.add_argument("--n_folds", type=int, default=None, help="Override config n_folds")
    parser.add_argument("--gpu_id", type=int, default=0, help="CUDA device ID")
    args = parser.parse_args()

    emb_paths = _flatten_path_args(args.embeddings)
    rice_emb_paths = _flatten_path_args(args.rice_embeddings)
    h5_paths = _flatten_path_args(args.residue_h5)
    rice_h5_paths = _flatten_path_args(args.rice_residue_h5)
    prior_h5_paths = _flatten_path_args(args.pair_prior_h5)

    if not emb_paths and not h5_paths:
        parser.error("Must specify either --embeddings (.pkl) or --residue_h5 (.h5).")

    with open(args.model, "r", encoding="utf-8") as f:
        model_cfg = yaml.safe_load(f)

    model_name = model_cfg["model"]["name"]
    if h5_paths and (prior_h5_paths or model_name.lower() == "unified_plant_ppi"):
        input_mode = "unified"
    elif h5_paths:
        input_mode = "residue"
    else:
        input_mode = "pooled"

    train_cfg = dict(model_cfg.get("training", {}))
    if args.epochs is not None:
        train_cfg["epochs"] = args.epochs
    if args.batch_size is not None:
        train_cfg["batch_size"] = args.batch_size
    if args.lr is not None:
        train_cfg["lr"] = args.lr
    if args.seed is not None:
        train_cfg["seed"] = args.seed
    if args.val_split_mode is not None:
        train_cfg["val_split_mode"] = args.val_split_mode
    if args.n_folds is not None:
        train_cfg["n_folds"] = args.n_folds

    resolved_train = {
        "epochs": int(train_cfg.get("epochs", 40)),
        "batch_size": int(
            train_cfg.get("batch_size", 128 if input_mode in ("residue", "unified") else 256)
        ),
        "lr": float(train_cfg.get("lr", 1e-3)),
        "weight_decay": float(train_cfg.get("weight_decay", 1e-4)),
        "warmup_epochs": int(train_cfg.get("warmup_epochs", 0)),
        "grad_clip": float(train_cfg.get("grad_clip", 1.0)),
        "val_split_mode": str(train_cfg.get("val_split_mode", "random_pair")),
        "val_fraction": float(train_cfg.get("val_fraction", 0.10)),
        "n_folds": int(train_cfg.get("n_folds", 1)),
        "patience": int(train_cfg.get("patience", 10)),
        "seed": int(train_cfg.get("seed", 42)),
        "symmetric_eval": bool(train_cfg.get("symmetric_eval", True)),
        "modality_dropout": float(train_cfg.get("modality_dropout", 0.0)),
        "calibrate_temperature": bool(train_cfg.get("calibrate_temperature", False)),
        "amp_dtype": str(train_cfg.get("amp_dtype", "fp32")),
        "loss": train_cfg.get("loss", "bce"),
        "ood": train_cfg.get("ood"),
        "embedding_stats": args.stats or train_cfg.get("embedding_stats"),
        "max_tokens": args.max_tokens or train_cfg.get("max_tokens"),
    }

    seed_everything(resolved_train["seed"])
    device = torch.device(f"cuda:{args.gpu_id}" if torch.cuda.is_available() else "cpu")

    print(f"=== PlantPPI Training: {args.exp_name} (mode={input_mode}, device={device}) ===")
    splits = load_dataset_suite(args.dataset)

    if input_mode in ("residue", "unified"):
        needed_prots = sorted(
            {p1 for pairs in splits.values() for p1, _, _ in pairs}
            | {p2 for pairs in splits.values() for _, p2, _ in pairs}
        )
        feature_dict, modality_dims = load_residue_h5_store(
            h5_paths,
            rice_h5_paths=rice_h5_paths if rice_h5_paths else None,
            needed_proteins=needed_prots,
            max_len=resolved_train["max_tokens"],
        )
    else:
        feature_dict, modality_dims = merge_multi_embeddings(
            emb_paths,
            rice_emb_paths=rice_emb_paths if rice_emb_paths else None,
            stats=resolved_train["embedding_stats"],
        )

    prior_map = None
    inter_dim = 1320
    if prior_h5_paths:
        prior_map, inter_dim = load_pair_prior_h5(prior_h5_paths)
        print(f"Loaded {len(prior_map):,} paired PPLM priors (inter_dim={inter_dim})")

    total_embed_dim = int(sum(modality_dims))
    print(
        f"Loaded {len(feature_dict):,} protein representations | "
        f"modality_dims={modality_dims} (total={total_embed_dim})"
    )

    raw_model_kwargs = dict(model_cfg["model"].get("kwargs", {}))
    if args.anchor_mode is not None:
        raw_model_kwargs["anchor_mode"] = args.anchor_mode

    model_kwargs = _resolve_model_kwargs(
        raw_model_kwargs,
        total_embed_dim=total_embed_dim,
        modality_dims=modality_dims,
        inter_dim=inter_dim if input_mode == "unified" else None,
    )

    run_dir = create_run_dir(args.exp_name, base_dir=args.output_root)
    resolved_cfg = {
        "exp_name": args.exp_name,
        "dataset": args.dataset,
        "input_mode": input_mode,
        "embeddings": emb_paths,
        "rice_embeddings": rice_emb_paths,
        "residue_h5": h5_paths,
        "rice_residue_h5": rice_h5_paths,
        "pair_prior_h5": prior_h5_paths,
        "modality_dims": modality_dims,
        "model": {"name": model_name, "kwargs": model_kwargs},
        "training": resolved_train,
    }
    save_config(run_dir, resolved_cfg)

    c1_all = filter_covered_pairs(splits["c1_train"], feature_dict, "c1_train")
    c1_degree_stats = compute_training_degree_stats(c1_all)

    folds = _build_internal_splits(
        c1_all,
        val_split_mode=resolved_train["val_split_mode"],
        val_fraction=resolved_train["val_fraction"],
        n_folds=resolved_train["n_folds"],
        seed=resolved_train["seed"],
    )

    amp_dtype_str = resolved_train["amp_dtype"].lower()
    eval_amp_dtype = (
        torch.bfloat16
        if amp_dtype_str == "bf16"
        else (torch.float16 if amp_dtype_str == "fp16" else None)
    )

    trained_models: List[Tuple[nn.Module, float, float, Optional[ProteinOODTrustEstimator]]] = []
    fold_diagnostics: List[Dict[str, float]] = []
    for f_idx, fold in enumerate(folds):
        seed_everything(resolved_train["seed"] + f_idx)
        model, temp, cal_bias, diag, ood_est = train_single_fold(
            fold_idx=f_idx,
            fold=fold,
            feature_dict=feature_dict,
            modality_dims=modality_dims,
            input_mode=input_mode,
            model_name=model_name,
            model_kwargs=model_kwargs,
            train_cfg=resolved_train,
            device=device,
            prior_map=prior_map,
            inter_dim=inter_dim,
        )
        trained_models.append((model, temp, cal_bias, ood_est))
        fold_diagnostics.append(diag)
        if len(folds) == 1:
            ckpt_path = Path(run_dir) / "best_model.pt"
        else:
            ckpt_path = Path(run_dir) / f"best_model_fold{f_idx}.pt"
        torch.save(model.state_dict(), ckpt_path)
        print(f"Saved checkpoint to {ckpt_path}")

    metrics_by_split: Dict[str, Dict[str, Any]] = {}
    for split_name, raw_pairs in splits.items():
        covered = filter_covered_pairs(raw_pairs, feature_dict, split_name)
        if not covered:
            print(f"[SKIP] {split_name}: no covered pairs available")
            continue

        fold_probs = []
        fold_gp_vars = []
        fold_ood_dists = []
        fold_gammas = []
        for model, temp, cal_bias, ood_est in trained_models:
            det = predict_logits(
                model,
                covered,
                feature_dict,
                device,
                input_mode=input_mode,
                symmetric=resolved_train["symmetric_eval"],
                amp_dtype=eval_amp_dtype,
                prior_map=prior_map,
                inter_dim=inter_dim,
                ood_estimator=ood_est,
                return_details=True,
            )
            fold_probs.append(logits_to_proba(det["logits"], temperature=temp, bias=cal_bias))
            if det["gp_var_mean"] is not None:
                fold_gp_vars.append(det["gp_var_mean"])
            if det["ood_dist_mean"] is not None:
                fold_ood_dists.append(det["ood_dist_mean"])
            if det["trust_gamma_mean"] is not None:
                fold_gammas.append(det["trust_gamma_mean"])
        scores = np.mean(fold_probs, axis=0)

        y_true = np.array([lbl for _, _, lbl in covered])
        save_predictions(run_dir, split_name, covered, scores)
        m = compute_metrics(y_true, scores)

        if fold_gp_vars:
            m["gp_variance_mean"] = float(np.mean(fold_gp_vars))
        if fold_ood_dists:
            m["mean_ood_dist"] = float(np.mean(fold_ood_dists))
        if fold_gammas:
            m["mean_trust_gamma"] = float(np.mean(fold_gammas))

        if split_name in ("c2_test", "c1_train"):
            deg_diag = compute_degree_shortcut_spearman(covered, scores, c1_degree_stats)
            m.update(deg_diag)

        if split_name == "c1_train":
            m["val_selection_auprc_mean"] = float(
                np.nanmean([d["val_selection_auprc"] for d in fold_diagnostics])
            )
            m["temperature_mean"] = float(
                np.mean([d["temperature"] for d in fold_diagnostics])
            )
            m["calibration_bias_mean"] = float(
                np.mean([d["calibration_bias"] for d in fold_diagnostics])
            )

        metrics_by_split[split_name] = m
        deg_note = (
            f" | DegRho(pos): {m['degree_spearman_pos']:.3f}"
            if "degree_spearman_pos" in m and not math.isnan(m["degree_spearman_pos"])
            else ""
        )
        var_note = (
            f" | GP_Var: {m['gp_variance_mean']:.4f}"
            if "gp_variance_mean" in m
            else ""
        )
        ood_note = (
            f" | OOD_d: {m['mean_ood_dist']:.4f} | Gamma: {m['mean_trust_gamma']:.3f}"
            if "mean_trust_gamma" in m
            else ""
        )
        print(
            f"  {split_name:<10} | AUPRC: {m['AUPRC']:.4f} | AUROC: {m['AUROC']:.4f} "
            f"| F1: {m['F1_Score']:.4f}{deg_note}{var_note}{ood_note}"
        )

    save_metrics(run_dir, metrics_by_split)
    print(f"Run artifacts saved to: {run_dir}")


if __name__ == "__main__":
    main()
