"""Dataset loading, sequence lookup, and PyTorch dataset helpers."""

import os
import pickle
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import yaml


HEADER_TOKENS = {"protein_a", "Protein1", "participant_a_id", "protein1"}

BUILTIN_SUITES = {
    "deeparappi": {
        "c1_train": "data/deeparappi/c1_train.tsv",
        "c2_test": "data/deeparappi/c2_test.tsv",
        "c3_test": "data/deeparappi/c3_test.tsv",
        "rice_test": "data/deeparappi/rice_test.tsv",
    },
    "esmarappi": {
        "c1_train": "data/esmarappi/c1_train.tsv",
        "c2_test": "data/esmarappi/c2_test.tsv",
        "c3_test": "data/esmarappi/c3_test.tsv",
    },
}


def is_header_row(parts: List[str]) -> bool:
    """Return True if a split TSV row is a header line."""
    if not parts:
        return True
    if parts[0] in HEADER_TOKENS:
        return True
    if len(parts) >= 3 and parts[2].lower() == "label":
        return True
    return False


def load_pairs(tsv_path: Union[str, Path]) -> List[Tuple[str, str, int]]:
    """Load (protein_a, protein_b, label) tuples from a canonical or legacy PPI TSV."""
    pairs: List[Tuple[str, str, int]] = []
    with open(tsv_path, "r", encoding="utf-8") as f:
        for idx, raw_line in enumerate(f):
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 3:
                continue
            if idx == 0 and is_header_row(parts):
                continue
            if is_header_row(parts):
                continue
            pairs.append((parts[0], parts[1], int(parts[2])))
    return pairs


def load_dataset_suite(
    suite_or_config: Union[str, Path],
    root_dir: Optional[Union[str, Path]] = None,
) -> Dict[str, List[Tuple[str, str, int]]]:
    """Load all splits for a built-in suite name or YAML dataset config file."""
    base = Path(root_dir) if root_dir is not None else Path(".")
    key = str(suite_or_config).lower()
    if key in BUILTIN_SUITES:
        split_paths = BUILTIN_SUITES[key]
    else:
        with open(suite_or_config, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        split_paths = cfg["splits"] if "splits" in cfg else cfg

    loaded: Dict[str, List[Tuple[str, str, int]]] = {}
    for split_name, rel_path in split_paths.items():
        if not rel_path:
            continue
        p = Path(rel_path)
        if not p.is_absolute():
            p = base / p
        loaded[split_name] = load_pairs(p)
    return loaded


def load_sequence_db(pkl_path: Union[str, Path]) -> Dict[str, str]:
    """Load a pickled {protein_id: sequence} dictionary."""
    if not os.path.exists(pkl_path):
        raise FileNotFoundError(f"Sequence database not found: {pkl_path}")
    with open(pkl_path, "rb") as f:
        return pickle.load(f)


def resolve_sequence(protein_id: str, seq_db: Dict[str, str]) -> Optional[str]:
    """Resolve protein sequence with exact, uppercase, and isoform-stripped fallback."""
    if protein_id in seq_db:
        return seq_db[protein_id]
    up = protein_id.upper()
    if up in seq_db:
        return seq_db[up]
    if "-" in protein_id:
        base = protein_id.split("-")[0]
        if base in seq_db:
            return seq_db[base]
        if base.upper() in seq_db:
            return seq_db[base.upper()]
    return None


class PairEmbeddingDataset:
    """PyTorch Dataset indexing pre-computed per-protein tensors by pair."""

    def __init__(
        self,
        pairs: List[Tuple[str, str, int]],
        embedding_dict: Dict[str, "torch.Tensor"],
        random_swap: bool = False,
    ) -> None:
        import torch  # noqa: F401

        self._torch = torch
        self.pairs = pairs
        self.embedding_dict = embedding_dict
        self.random_swap = random_swap

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int):
        p1, p2, label = self.pairs[idx]
        if self.random_swap and self._torch.rand(1).item() < 0.5:
            p1, p2 = p2, p1
        return self.embedding_dict[p1], self.embedding_dict[p2], float(label)
