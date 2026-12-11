"""Leakage-free internal splitting and degree-bias diagnostics for C1 training."""

from collections import defaultdict
from typing import Dict, List, Sequence, Set, Tuple

import numpy as np
from scipy.stats import spearmanr
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit


PairRecord = Tuple[str, str, int]


def _collect_protein_stratification(
    pairs: Sequence[PairRecord],
) -> Tuple[List[str], np.ndarray]:
    """Return sorted unique proteins and binary indicator of positive-edge participation."""
    prot_has_pos: Dict[str, int] = {}
    for p1, p2, lbl in pairs:
        if p1 not in prot_has_pos:
            prot_has_pos[p1] = 0
        if p2 not in prot_has_pos:
            prot_has_pos[p2] = 0
        if int(lbl) == 1:
            prot_has_pos[p1] = 1
            prot_has_pos[p2] = 1
    prots = sorted(prot_has_pos.keys())
    labels = np.array([prot_has_pos[p] for p in prots], dtype=int)
    return prots, labels


def _partition_pairs_by_proteins(
    pairs: Sequence[PairRecord],
    train_prots: Set[str],
    val_prots: Set[str],
) -> Dict[str, object]:
    """Assign pairs strictly into train (C1), val_c2 (1 unseen), and val_c3 (2 unseen)."""
    train_pairs: List[PairRecord] = []
    val_c2_pairs: List[PairRecord] = []
    val_c3_pairs: List[PairRecord] = []

    for p1, p2, lbl in pairs:
        in_val_1 = p1 in val_prots
        in_val_2 = p2 in val_prots
        if not in_val_1 and not in_val_2:
            train_pairs.append((p1, p2, int(lbl)))
        elif in_val_1 and in_val_2:
            val_c3_pairs.append((p1, p2, int(lbl)))
        else:
            val_c2_pairs.append((p1, p2, int(lbl)))

    return {
        "train_pairs": train_pairs,
        "val_c2_pairs": val_c2_pairs,
        "val_c3_pairs": val_c3_pairs,
        "train_prots": train_prots,
        "val_prots": val_prots,
    }


def make_protein_disjoint_split(
    pairs: Sequence[PairRecord],
    val_protein_fraction: float = 0.18,
    seed: int = 42,
) -> Dict[str, object]:
    """
    Create a strict protein-disjoint internal validation split EXCLUSIVELY from `c1_train`.

    Holds out `val_protein_fraction` of unique proteins (stratified by positive-edge
    participation) so `train_prots` and `val_prots` have zero overlap, producing:
      - `train_pairs`: both proteins in `train_prots`
      - `val_c2_pairs`: exactly one protein in `val_prots` (internal C2 proxy)
      - `val_c3_pairs`: both proteins in `val_prots` (internal C3 proxy)
    """
    prots, strat_labels = _collect_protein_stratification(pairs)
    n_prots = len(prots)
    if n_prots < 4:
        raise ValueError(
            f"Need at least 4 unique proteins for protein-disjoint split, got {n_prots}."
        )

    n_val = max(2, int(round(n_prots * val_protein_fraction)))
    n_val = min(n_val, n_prots - 2)

    can_stratify = (
        len(np.unique(strat_labels)) == 2
        and int(np.sum(strat_labels == 1)) >= 2
        and int(np.sum(strat_labels == 0)) >= 2
        and n_val >= 2
        and (n_prots - n_val) >= 2
    )

    if can_stratify:
        sss = StratifiedShuffleSplit(n_splits=1, test_size=n_val, random_state=seed)
        train_idx, val_idx = next(sss.split(np.zeros(n_prots), strat_labels))
    else:
        rng = np.random.RandomState(seed)
        perm = rng.permutation(n_prots)
        val_idx = perm[:n_val]
        train_idx = perm[n_val:]

    train_prots = {prots[i] for i in train_idx}
    val_prots = {prots[i] for i in val_idx}
    return _partition_pairs_by_proteins(pairs, train_prots, val_prots)


def make_protein_disjoint_folds(
    pairs: Sequence[PairRecord],
    n_folds: int = 5,
    seed: int = 42,
) -> List[Dict[str, object]]:
    """
    Build `n_folds` protein-disjoint cross-validation folds exclusively within `c1_train`.
    """
    if n_folds < 2:
        raise ValueError(f"n_folds must be >= 2, got {n_folds}")

    prots, strat_labels = _collect_protein_stratification(pairs)
    n_prots = len(prots)
    if n_prots < n_folds * 2:
        raise ValueError(
            f"Too few unique proteins ({n_prots}) for {n_folds}-fold protein-disjoint CV."
        )

    can_stratify = (
        len(np.unique(strat_labels)) == 2
        and int(np.sum(strat_labels == 1)) >= n_folds
        and int(np.sum(strat_labels == 0)) >= n_folds
    )

    folds: List[Dict[str, object]] = []
    if can_stratify:
        skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
        splitter = skf.split(np.zeros(n_prots), strat_labels)
    else:
        rng = np.random.RandomState(seed)
        perm = rng.permutation(n_prots)
        chunks = np.array_split(perm, n_folds)
        splitter = [
            (np.concatenate([chunks[j] for j in range(n_folds) if j != i]), chunks[i])
            for i in range(n_folds)
        ]

    for train_idx, val_idx in splitter:
        train_prots = {prots[i] for i in train_idx}
        val_prots = {prots[i] for i in val_idx}
        folds.append(_partition_pairs_by_proteins(pairs, train_prots, val_prots))
    return folds


def compute_training_degree_stats(
    train_pairs: Sequence[PairRecord],
) -> Dict[str, Dict[str, float]]:
    """Compute per-protein positive/negative/total degrees strictly from training pairs."""
    pos_deg: Dict[str, int] = defaultdict(int)
    neg_deg: Dict[str, int] = defaultdict(int)

    for p1, p2, lbl in train_pairs:
        if int(lbl) == 1:
            pos_deg[p1] += 1
            pos_deg[p2] += 1
        else:
            neg_deg[p1] += 1
            neg_deg[p2] += 1

    all_prots = set(pos_deg.keys()) | set(neg_deg.keys())
    stats: Dict[str, Dict[str, float]] = {}
    for p in all_prots:
        pd = pos_deg[p]
        nd = neg_deg[p]
        tot = pd + nd
        stats[p] = {
            "pos_deg": float(pd),
            "neg_deg": float(nd),
            "total_deg": float(tot),
            "pos_ratio": float(pd / max(1, tot)),
        }
    return stats


def compute_degree_shortcut_spearman(
    pairs: Sequence[PairRecord],
    scores: Sequence[float],
    degree_stats: Dict[str, Dict[str, float]],
) -> Dict[str, float]:
    """
    Measure Spearman correlation between predicted PPI scores and training node degrees.

    Evaluated on pairs containing at least one protein seen in `degree_stats` (e.g., C2),
    providing a direct diagnostic of node-degree shortcutting (Bernett et al., 2024).
    """
    seen_scores: List[float] = []
    seen_pos_deg: List[float] = []
    seen_total_deg: List[float] = []

    for (p1, p2, _), score in zip(pairs, scores):
        s1 = degree_stats.get(p1)
        s2 = degree_stats.get(p2)
        if s1 is None and s2 is None:
            continue
        p_deg = (s1["pos_deg"] if s1 else 0.0) + (s2["pos_deg"] if s2 else 0.0)
        t_deg = (s1["total_deg"] if s1 else 0.0) + (s2["total_deg"] if s2 else 0.0)
        seen_scores.append(float(score))
        seen_pos_deg.append(p_deg)
        seen_total_deg.append(t_deg)

    if len(seen_scores) < 5:
        return {"degree_spearman_pos": float("nan"), "degree_spearman_total": float("nan")}

    rho_pos = float(spearmanr(seen_scores, seen_pos_deg).statistic)
    rho_tot = float(spearmanr(seen_scores, seen_total_deg).statistic)
    return {
        "degree_spearman_pos": rho_pos,
        "degree_spearman_total": rho_tot,
    }
