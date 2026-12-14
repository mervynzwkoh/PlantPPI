"""Unsupervised C1-only Out-of-Distribution (OOD) trust estimator for PlantPPI.

Fits a leave-one-out cosine k-NN distance model strictly on `c1_train` fold proteins
and calibrates its threshold quantile strictly on internal C1 `val_c3` pairs (zero
leakage from `c2_test`, `c3_test`, or `rice_test`). Optionally combines embedding
OOD distance with standardized SNGP epistemic variance to output a smooth, symmetric
trust gate `gamma in [gamma_min, 1.0]`.
"""

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch


PairRecord = Tuple[str, str, int]


def _protein_unit_vector(tensor: torch.Tensor) -> torch.Tensor:
    """Convert `[D]` or `[L, D]` protein tensor to an L2-normalized float32 `[D]` vector."""
    t = tensor.detach().cpu().float()
    if t.ndim >= 2:
        t = t.mean(dim=0)
    t = t.reshape(-1)
    norm = torch.norm(t, p=2).clamp(min=1e-8)
    return t / norm


class ProteinOODTrustEstimator:
    """
    Strictly C1-fitted unsupervised OOD distance & trust-gate estimator.

    Attributes:
        k: Number of nearest neighbors in cosine space.
        gamma_min: Minimum trust weight assigned to the plant-adapted unified head.
        kappa: Sigmoid steepness around `tau_c1`.
        val_quantile: Quantile of C1 internal `val_c3` OOD scores setting `tau_c1`.
        gp_weight: Weight on standardized SNGP epistemic variance (`0.0` = embedding only).
    """

    def __init__(
        self,
        k: int = 15,
        gamma_min: float = 0.20,
        kappa: float = 1.5,
        val_quantile: float = 0.85,
        gp_weight: float = 0.35,
    ) -> None:
        self.k = int(k)
        self.gamma_min = float(gamma_min)
        self.kappa = float(kappa)
        self.val_quantile = float(val_quantile)
        self.gp_weight = float(gp_weight)

        self._train_prots: List[str] = []
        self._prot_to_ref_idx: Dict[str, int] = {}
        self._ref_mat: Optional[torch.Tensor] = None  # [N_tr, D] normalized
        self._prot_dist_cache: Dict[str, float] = {}

        self.emb_mean: float = 0.0
        self.emb_std: float = 1.0
        self.gp_mean: float = 0.0
        self.gp_std: float = 1.0
        self.use_gp: bool = False
        self.tau_c1: float = 1.0
        self.is_calibrated: bool = False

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
        vecs = [_protein_unit_vector(feature_dict[p]) for p in valid]
        self._ref_mat = torch.stack(vecs, dim=0)  # [N_tr, D]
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
        """Compute leave-one-out mean top-k cosine distance for each protein."""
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
                q = torch.stack(
                    [_protein_unit_vector(feature_dict[p]) for p in chunk], dim=0
                ).to(calc_dev)
                sim = q @ ref.transpose(0, 1)  # [B, N_tr]
                # Leave-one-out masking for proteins present in train_prots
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
        """Compute strictly symmetric pair OOD distance `max(d(A), d(B))`."""
        if not pairs:
            return np.array([], dtype=np.float32)
        prots = list({p1 for p1, _, _ in pairs} | {p2 for _, p2, _ in pairs})
        dmap = self.score_proteins(prots, feature_dict, device=device)
        out = np.empty(len(pairs), dtype=np.float32)
        for i, (p1, p2, _) in enumerate(pairs):
            out[i] = max(dmap.get(p1, 1.0), dmap.get(p2, 1.0))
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

    def compute_trust_gamma(
        self,
        pair_ood_dists: np.ndarray,
        gp_vars: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Map pair OOD distances (+ optional GP variance) to trust weights in `[gamma_min, 1]`."""
        d = np.asarray(pair_ood_dists, dtype=np.float32)
        if len(d) == 0:
            return np.array([], dtype=np.float32)
        z_emb = (d - self.emb_mean) / max(self.emb_std, 1e-4)
        if self.use_gp and gp_vars is not None and len(gp_vars) == len(d):
            z_gp = (np.asarray(gp_vars, dtype=np.float32) - self.gp_mean) / max(self.gp_std, 1e-5)
            z_comb = (1.0 - self.gp_weight) * z_emb + self.gp_weight * z_gp
        else:
            z_comb = z_emb

        arg = np.clip(-self.kappa * (z_comb - self.tau_c1), -30.0, 30.0)
        sig = 1.0 / (1.0 + np.exp(-arg))
        gamma = self.gamma_min + (1.0 - self.gamma_min) * sig
        return gamma.astype(np.float32)

    def state_dict(self) -> Dict[str, float]:
        return {
            "k": float(self.k),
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
