"""Unsupervised C1-only Out-of-Distribution (OOD) trust estimator for PlantPPI.

Fits a leave-one-out k-NN distance model strictly on `c1_train` fold proteins and
calibrates its threshold quantile strictly on internal C1 `val_c3` pairs (zero
leakage from `c2_test`, `c3_test`, or `rice_test`). Optionally combines embedding
OOD distance with standardized SNGP epistemic variance to output a smooth, symmetric
trust gate `gamma in [gamma_min, 1.0]`.

Priority 1 (Phylogeny-Aware OOD) upgrades:
  - Modality slicing (`exclude_last_modality` or `ood_modality_indices`) so sequence-shift
    OOD distance is measured on sequence-divergence PLMs (e.g. ESM-2 / ESM-C) without
    dilution from fold-conserved structural 3Di tokens (ProstT5).
  - C1-standardized Euclidean k-NN (`distance_metric="standardized_l2"`): removes PLM
    mean-cone anisotropy and equalizes channel scales strictly using `c1_train` stats
    while preserving radial distance from the Arabidopsis manifold (unlike centered cosine,
    which collapses radial shifts back onto the unit sphere).
  - Configurable `k` (e.g. `k=3` closest-homolog proxy) and `pair_agg` (`max`/`mean`/`mean_max`).
"""

import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch


PairRecord = Tuple[str, str, int]


def _resolve_slices(
    modality_dims: Optional[Sequence[int]],
    ood_modality_indices: Optional[Sequence[int]],
    exclude_last_modality: bool,
) -> Optional[List[Tuple[int, int]]]:
    """Compute contiguous `(start, end)` channel slices for selected OOD modalities."""
    if not modality_dims:
        return None
    dims = [int(d) for d in modality_dims]
    n_mod = len(dims)
    if n_mod <= 1:
        return None

    if ood_modality_indices is not None:
        chosen = sorted({int(i) for i in ood_modality_indices if 0 <= int(i) < n_mod})
    elif exclude_last_modality:
        chosen = list(range(n_mod - 1))
    else:
        return None

    if not chosen or len(chosen) == n_mod:
        return None

    offsets: List[Tuple[int, int]] = []
    cur = 0
    for d in dims:
        offsets.append((cur, cur + d))
        cur += d
    return [offsets[i] for i in chosen]


def _protein_raw_vector(
    tensor: torch.Tensor,
    slices: Optional[List[Tuple[int, int]]] = None,
) -> torch.Tensor:
    """Convert `[D]` or `[L, D]` protein tensor to a mean-pooled float32 `[D_ood]` vector."""
    t = tensor.detach().cpu().float()
    if t.ndim >= 2:
        t = t.mean(dim=0)
    t = t.reshape(-1)
    if slices:
        parts = [t[s:e] for s, e in slices if e <= t.shape[0]]
        if parts:
            t = torch.cat(parts, dim=0)
    return t


class ProteinOODTrustEstimator:
    """
    Strictly C1-fitted unsupervised OOD distance & trust-gate estimator.

    Attributes:
        k: Number of nearest neighbors.
        gamma_min: Minimum trust weight assigned to the plant-adapted unified head.
        kappa: Sigmoid steepness around `tau_c1`.
        val_quantile: Quantile of C1 internal `val_c3` OOD scores setting `tau_c1`.
        gp_weight: Weight on standardized SNGP epistemic variance (`0.0` = embedding only).
        distance_metric: `"cosine"` (raw L2-normalized cosine) or `"standardized_l2"`
            (C1-standardized Euclidean k-NN preserving radial OOD distance).
        pair_agg: Symmetric pair distance aggregation (`max`, `mean`, or `mean_max`).
        modality_dims: Optional list of concatenated backbone dimensions.
        ood_modality_indices: Optional explicit indices of modalities to use for OOD.
        exclude_last_modality: If True and >=2 modalities exist, drop trailing structural modality.
    """

    def __init__(
        self,
        k: int = 15,
        gamma_min: float = 0.20,
        kappa: float = 1.5,
        val_quantile: float = 0.85,
        gp_weight: float = 0.35,
        distance_metric: str = "cosine",
        pair_agg: str = "max",
        modality_dims: Optional[Sequence[int]] = None,
        ood_modality_indices: Optional[Sequence[int]] = None,
        exclude_last_modality: bool = False,
    ) -> None:
        self.k = int(k)
        self.gamma_min = float(gamma_min)
        self.kappa = float(kappa)
        self.val_quantile = float(val_quantile)
        self.gp_weight = float(gp_weight)
        self.distance_metric = str(distance_metric).lower()
        if self.distance_metric not in ("cosine", "standardized_l2"):
            raise ValueError(
                f"Invalid distance_metric '{distance_metric}'. "
                "Choose from: cosine, standardized_l2"
            )
        self.pair_agg = str(pair_agg).lower()
        if self.pair_agg not in ("max", "mean", "mean_max"):
            raise ValueError(
                f"Invalid pair_agg '{pair_agg}'. Choose from: max, mean, mean_max"
            )
        self._slices = _resolve_slices(
            modality_dims=modality_dims,
            ood_modality_indices=ood_modality_indices,
            exclude_last_modality=exclude_last_modality,
        )

        self._train_prots: List[str] = []
        self._prot_to_ref_idx: Dict[str, int] = {}
        self._feat_mean: Optional[torch.Tensor] = None
        self._feat_scale: Optional[torch.Tensor] = None
        self._ref_mat: Optional[torch.Tensor] = None  # [N_tr, D_ood]
        self._prot_dist_cache: Dict[str, float] = {}
        self.ood_dim: int = 0

        self.emb_mean: float = 0.0
        self.emb_std: float = 1.0
        self.gp_mean: float = 0.0
        self.gp_std: float = 1.0
        self.use_gp: bool = False
        self.tau_c1: float = 1.0
        self.is_calibrated: bool = False

    def _transform_batch(self, raw_mat: torch.Tensor) -> torch.Tensor:
        if self.distance_metric == "standardized_l2":
            assert self._feat_mean is not None and self._feat_scale is not None
            return (raw_mat - self._feat_mean.unsqueeze(0)) / self._feat_scale.unsqueeze(0)
        norms = torch.norm(raw_mat, p=2, dim=-1, keepdim=True).clamp(min=1e-8)
        return raw_mat / norms

    def fit_proteins(
        self,
        train_prots: Sequence[str],
        feature_dict: Dict[str, torch.Tensor],
    ) -> "ProteinOODTrustEstimator":
        """Index unique training proteins strictly from the current C1 training fold."""
        valid = sorted({p for p in train_prots if p in feature_dict})
        if len(valid) < 2:
            raise ValueError(
                f"Need at least 2 covered training proteins for OOD fit, got {len(valid)}."
            )
        self._train_prots = valid
        self._prot_to_ref_idx = {p: i for i, p in enumerate(valid)}

        raw = torch.stack(
            [_protein_raw_vector(feature_dict[p], slices=self._slices) for p in valid],
            dim=0,
        )  # [N_tr, D_ood]
        self.ood_dim = int(raw.shape[1])

        if self.distance_metric == "standardized_l2":
            self._feat_mean = raw.mean(dim=0)
            std = raw.std(dim=0, unbiased=False).clamp(min=1e-4)
            self._feat_scale = std * math.sqrt(float(self.ood_dim))
        else:
            self._feat_mean = None
            self._feat_scale = None

        self._ref_mat = self._transform_batch(raw)
        self._prot_dist_cache.clear()
        return self

    @torch.no_grad()
    def score_proteins(
        self,
        proteins: Sequence[str],
        feature_dict: Dict[str, torch.Tensor],
        batch_size: int = 1024,
        device: Optional[torch.device] = None,
    ) -> Dict[str, float]:
        """Compute leave-one-out mean top-k distance for each protein."""
        if self._ref_mat is None:
            raise RuntimeError("Call fit_proteins(...) before scoring proteins.")

        missing = [
            p for p in sorted(set(proteins)) if p not in self._prot_dist_cache and p in feature_dict
        ]
        if missing:
            calc_dev = device if (device is not None and device.type == "cuda") else torch.device("cpu")
            ref = self._ref_mat.to(calc_dev)
            k_eff = min(self.k, max(1, ref.shape[0] - 1))

            for start in range(0, len(missing), batch_size):
                chunk = missing[start : start + batch_size]
                raw_q = torch.stack(
                    [_protein_raw_vector(feature_dict[p], slices=self._slices) for p in chunk],
                    dim=0,
                )
                q = self._transform_batch(raw_q).to(calc_dev)

                if self.distance_metric == "standardized_l2":
                    dist_mat = torch.cdist(q, ref, p=2)  # [B, N_tr]
                    for row_i, p in enumerate(chunk):
                        ref_idx = self._prot_to_ref_idx.get(p)
                        if ref_idx is not None:
                            dist_mat[row_i, ref_idx] = 1e6
                    topk_d = torch.topk(dist_mat, k=k_eff, dim=-1, largest=False).values
                    dists = topk_d.mean(dim=-1).detach().cpu().numpy()
                else:
                    sim = q @ ref.transpose(0, 1)  # [B, N_tr]
                    for row_i, p in enumerate(chunk):
                        ref_idx = self._prot_to_ref_idx.get(p)
                        if ref_idx is not None:
                            sim[row_i, ref_idx] = -2.0
                    topk_sim = torch.topk(sim, k=k_eff, dim=-1).values
                    dists = (1.0 - topk_sim.mean(dim=-1)).detach().cpu().numpy()

                for p, d in zip(chunk, dists):
                    self._prot_dist_cache[p] = float(d)

        return {p: self._prot_dist_cache[p] for p in proteins if p in self._prot_dist_cache}

    def score_pairs(
        self,
        pairs: Sequence[PairRecord],
        feature_dict: Dict[str, torch.Tensor],
        device: Optional[torch.device] = None,
    ) -> np.ndarray:
        """Compute strictly symmetric pair OOD distance using `pair_agg`."""
        if not pairs:
            return np.array([], dtype=np.float32)
        prots = list({p1 for p1, _, _ in pairs} | {p2 for _, p2, _ in pairs})
        dmap = self.score_proteins(prots, feature_dict, device=device)
        out = np.empty(len(pairs), dtype=np.float32)
        for i, (p1, p2, _) in enumerate(pairs):
            da = dmap.get(p1, 1.0)
            db = dmap.get(p2, 1.0)
            if self.pair_agg == "max":
                out[i] = max(da, db)
            elif self.pair_agg == "mean":
                out[i] = 0.5 * (da + db)
            else:  # mean_max
                out[i] = 0.5 * (0.5 * (da + db) + max(da, db))
        return out

    def calibrate_from_val(
        self,
        val_pairs: Sequence[PairRecord],
        feature_dict: Dict[str, torch.Tensor],
        val_gp_vars: Optional[np.ndarray] = None,
        device: Optional[torch.device] = None,
    ) -> Dict[str, float]:
        """Calibrate standardization stats and `tau_c1` strictly on internal C1 val pairs."""
        d_val = self.score_pairs(val_pairs, feature_dict, device=device)
        if len(d_val) == 0:
            self.emb_mean, self.emb_std = 0.0, 1.0
            self.use_gp = False
            self.tau_c1 = 1.0
            self.is_calibrated = True
            return self.state_dict()

        self.emb_mean = float(np.mean(d_val))
        self.emb_std = float(max(np.std(d_val), 1e-4))
        z_emb = (d_val - self.emb_mean) / self.emb_std

        if (
            val_gp_vars is not None
            and len(val_gp_vars) == len(d_val)
            and self.gp_weight > 0.0
            and float(np.std(val_gp_vars)) > 1e-7
        ):
            self.gp_mean = float(np.mean(val_gp_vars))
            self.gp_std = float(max(np.std(val_gp_vars), 1e-5))
            self.use_gp = True
            z_gp = (val_gp_vars - self.gp_mean) / self.gp_std
            z_comb = (1.0 - self.gp_weight) * z_emb + self.gp_weight * z_gp
        else:
            self.gp_mean = 0.0
            self.gp_std = 1.0
            self.use_gp = False
            z_comb = z_emb

        self.tau_c1 = float(np.quantile(z_comb, self.val_quantile))
        self.is_calibrated = True
        return self.state_dict()

    def compute_standardized_ood(
        self,
        pair_ood_dists: np.ndarray,
        gp_vars: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Compute standardized C1-calibrated OOD z-score for diagnostics and gating."""
        d = np.asarray(pair_ood_dists, dtype=np.float32)
        if len(d) == 0:
            return np.array([], dtype=np.float32)
        z_emb = (d - self.emb_mean) / max(self.emb_std, 1e-4)
        if self.use_gp and gp_vars is not None and len(gp_vars) == len(d):
            z_gp = (np.asarray(gp_vars, dtype=np.float32) - self.gp_mean) / max(self.gp_std, 1e-5)
            return ((1.0 - self.gp_weight) * z_emb + self.gp_weight * z_gp).astype(np.float32)
        return z_emb.astype(np.float32)

    def compute_trust_gamma(
        self,
        pair_ood_dists: np.ndarray,
        gp_vars: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Map pair OOD distances (+ optional GP variance) to trust weights in `[gamma_min, 1]`."""
        z_comb = self.compute_standardized_ood(pair_ood_dists, gp_vars=gp_vars)
        if len(z_comb) == 0:
            return np.array([], dtype=np.float32)

        arg = np.clip(-self.kappa * (z_comb - self.tau_c1), -30.0, 30.0)
        sig = 1.0 / (1.0 + np.exp(-arg))
        gamma = self.gamma_min + (1.0 - self.gamma_min) * sig
        return gamma.astype(np.float32)

    def state_dict(self) -> Dict[str, float]:
        return {
            "k": float(self.k),
            "ood_dim": float(self.ood_dim),
            "is_standardized_l2": float(1.0 if self.distance_metric == "standardized_l2" else 0.0),
            "gamma_min": float(self.gamma_min),
            "kappa": float(self.kappa),
            "val_quantile": float(self.val_quantile),
            "gp_weight": float(self.gp_weight),
            "emb_mean": float(self.emb_mean),
            "emb_std": float(self.emb_std),
            "gp_mean": float(self.gp_mean),
            "gp_std": float(self.gp_std),
            "use_gp": float(1.0 if self.use_gp else 0.0),
            "tau_c1": float(self.tau_c1),
        }
