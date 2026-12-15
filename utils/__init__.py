"""Shared utilities for PlantPPI."""

from utils.data import (
    MultiFeaturePairDataset,
    PairEmbeddingDataset,
    ResidueHDF5PairDataset,
    ResidueRAMPairDataset,
    UnifiedPairDataset,
    collate_residue_pairs,
    collate_unified_pairs,
    load_dataset_suite,
    load_embedding_dict,
    load_pair_prior_h5,
    load_pairs,
    load_residue_h5_store,
    load_sequence_db,
    lookup_pair_prior,
    merge_multi_embeddings,
    resolve_sequence,
)
from utils.metrics import DEEPARAPPI_BASELINES, ESMARAPPI_BASELINES, compute_metrics
try:
    from utils.ood import ProteinOODTrustEstimator
except ImportError:  # pragma: no cover - optional when torch is absent
    ProteinOODTrustEstimator = None  # type: ignore[assignment]
from utils.runs import create_run_dir, save_config, save_metrics, save_predictions
from utils.splits import (
    compute_degree_shortcut_spearman,
    compute_training_degree_stats,
    make_protein_disjoint_folds,
    make_protein_disjoint_split,
)

__all__ = [
    "MultiFeaturePairDataset",
    "PairEmbeddingDataset",
    "ResidueHDF5PairDataset",
    "ResidueRAMPairDataset",
    "UnifiedPairDataset",
    "collate_residue_pairs",
    "collate_unified_pairs",
    "load_dataset_suite",
    "load_embedding_dict",
    "load_pair_prior_h5",
    "load_pairs",
    "load_residue_h5_store",
    "load_sequence_db",
    "lookup_pair_prior",
    "merge_multi_embeddings",
    "resolve_sequence",
    "ProteinOODTrustEstimator",
    "DEEPARAPPI_BASELINES",
    "ESMARAPPI_BASELINES",
    "compute_metrics",
    "create_run_dir",
    "save_config",
    "save_metrics",
    "save_predictions",
    "compute_degree_shortcut_spearman",
    "compute_training_degree_stats",
    "make_protein_disjoint_folds",
    "make_protein_disjoint_split",
]
