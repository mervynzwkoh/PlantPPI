"""Dataset loading, sequence lookup, and PyTorch dataset helpers."""

import os
import pickle
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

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


def load_embedding_dict(
    pkl_path: Union[str, Path],
    stats: Optional[Sequence[str]] = None,
) -> Dict[str, "torch.Tensor"]:
    """
    Load a pickled `{protein_id: Tensor | ndarray | dict[stat -> Tensor]}` file.

    When values are dicts (e.g. `{"mean": ..., "max": ..., "std": ...}` produced by
    `scripts/extract_plm_features.py`), concatenates the requested `stats` in order
    (defaults to `("mean", "max")` if present, else sorted keys).
    """
    import torch

    with open(pkl_path, "rb") as f:
        raw = pickle.load(f)

    out: Dict[str, torch.Tensor] = {}
    for k, v in raw.items():
        if isinstance(v, dict):
            if stats is not None:
                chosen_keys = list(stats)
            elif "mean" in v and "max" in v:
                chosen_keys = ["mean", "max"]
            else:
                chosen_keys = sorted(v.keys())
            parts = []
            for sk in chosen_keys:
                if sk not in v:
                    raise KeyError(
                        f"Stat '{sk}' missing for protein '{k}' in {pkl_path}. "
                        f"Available keys: {sorted(v.keys())}"
                    )
                t = (
                    v[sk].detach().cpu().float()
                    if torch.is_tensor(v[sk])
                    else torch.as_tensor(v[sk], dtype=torch.float32)
                )
                parts.append(t.reshape(-1))
            out[k] = torch.cat(parts, dim=0)
        else:
            t = (
                v.detach().cpu().float()
                if torch.is_tensor(v)
                else torch.as_tensor(v, dtype=torch.float32)
            )
            out[k] = t.reshape(-1)
    return out


def merge_multi_embeddings(
    emb_paths: Sequence[Union[str, Path]],
    rice_emb_paths: Optional[Sequence[Union[str, Path]]] = None,
    stats: Optional[Sequence[str]] = None,
) -> Tuple[Dict[str, "torch.Tensor"], List[int]]:
    """
    Load and concatenate one or more per-protein `.pkl` embedding files by protein ID.

    If `rice_emb_paths` is provided, it must align 1-to-1 with `emb_paths` (same
    backbones in the same order) so Rice proteins receive the exact same modality layout.
    Returns `(merged_dict, modality_dims)`.
    """
    import torch

    if not emb_paths:
        raise ValueError("emb_paths must contain at least one embedding file.")

    if rice_emb_paths:
        if len(rice_emb_paths) != len(emb_paths):
            raise ValueError(
                f"rice_emb_paths length ({len(rice_emb_paths)}) must match "
                f"emb_paths length ({len(emb_paths)})."
            )

    per_backbone: List[Dict[str, torch.Tensor]] = []
    modality_dims: List[int] = []
    for idx, p in enumerate(emb_paths):
        d = load_embedding_dict(p, stats=stats)
        if rice_emb_paths and rice_emb_paths[idx] and os.path.exists(rice_emb_paths[idx]):
            d.update(load_embedding_dict(rice_emb_paths[idx], stats=stats))
        if not d:
            raise ValueError(f"Loaded empty embedding dictionary from {p}")
        sample_tensor = next(iter(d.values()))
        modality_dims.append(int(sample_tensor.numel()))
        per_backbone.append(d)

    if len(per_backbone) == 1:
        return per_backbone[0], modality_dims

    common_prots = set(per_backbone[0].keys())
    for d in per_backbone[1:]:
        common_prots &= set(d.keys())

    merged = {
        prot: torch.cat([d[prot] for d in per_backbone], dim=0)
        for prot in common_prots
    }
    return merged, modality_dims


class MultiFeaturePairDataset:
    """
    Pairwise dataset supporting concatenated multi-PLM embeddings and modality dropout.
    """

    def __init__(
        self,
        pairs: List[Tuple[str, str, int]],
        embedding_dict: Dict[str, "torch.Tensor"],
        modality_dims: Optional[Sequence[int]] = None,
        random_swap: bool = False,
        modality_dropout: float = 0.0,
    ) -> None:
        import torch

        self._torch = torch
        self.pairs = pairs
        self.embedding_dict = embedding_dict
        self.modality_dims = list(modality_dims) if modality_dims else None
        self.random_swap = random_swap
        self.modality_dropout = float(modality_dropout)

    def __len__(self) -> int:
        return len(self.pairs)

    def _apply_modality_dropout(
        self, xa: "torch.Tensor", xb: "torch.Tensor"
    ) -> Tuple["torch.Tensor", "torch.Tensor"]:
        if (
            self.modality_dropout <= 0.0
            or not self.modality_dims
            or len(self.modality_dims) < 2
        ):
            return xa, xb
        n_mod = len(self.modality_dims)
        keep = [
            self._torch.rand(1).item() >= self.modality_dropout for _ in range(n_mod)
        ]
        if not any(keep):
            keep[int(self._torch.randint(0, n_mod, (1,)).item())] = True
        if all(keep):
            return xa, xb

        scale = n_mod / float(sum(keep))
        out_a, out_b = [], []
        offset = 0
        for dim, k in zip(self.modality_dims, keep):
            sa = xa[offset : offset + dim]
            sb = xb[offset : offset + dim]
            if k:
                out_a.append(sa * scale)
                out_b.append(sb * scale)
            else:
                out_a.append(self._torch.zeros_like(sa))
                out_b.append(self._torch.zeros_like(sb))
            offset += dim
        return self._torch.cat(out_a, dim=0), self._torch.cat(out_b, dim=0)

    def __getitem__(self, idx: int):
        p1, p2, label = self.pairs[idx]
        if self.random_swap and self._torch.rand(1).item() < 0.5:
            p1, p2 = p2, p1
        xa = self.embedding_dict[p1]
        xb = self.embedding_dict[p2]
        if self.modality_dropout > 0.0:
            xa, xb = self._apply_modality_dropout(xa, xb)
        return xa, xb, float(label)


class ResidueHDF5PairDataset:
    """
    Pairwise dataset for variable-length or segment-pooled `[L, D]` HDF5 caches.

    Supports merging multiple HDF5 files (e.g., Arabidopsis + Rice) and optional
    in-RAM preloading for fast GPU training when caches fit in host memory.
    """

    def __init__(
        self,
        pairs: List[Tuple[str, str, int]],
        h5_paths: Union[str, Path, Sequence[Union[str, Path]]],
        random_swap: bool = False,
        preload_ram: bool = False,
        max_len: Optional[int] = None,
    ) -> None:
        import h5py
        import torch

        self._h5py = h5py
        self._torch = torch
        self.pairs = pairs
        self.random_swap = random_swap
        self.max_len = max_len

        if isinstance(h5_paths, (str, Path)):
            self.h5_paths = [str(h5_paths)]
        else:
            self.h5_paths = [str(p) for p in h5_paths if p and os.path.exists(str(p))]

        self._handles: Optional[List[object]] = None
        self._prot_to_file: Dict[str, int] = {}
        self._ram_cache: Optional[Dict[str, "torch.Tensor"]] = {} if preload_ram else None

        needed = {p1 for p1, _, _ in pairs} | {p2 for _, p2, _ in pairs}
        for file_idx, path in enumerate(self.h5_paths):
            with h5py.File(path, "r") as f:
                grp = f["embeddings"] if "embeddings" in f else f
                for key in grp.keys():
                    if key in needed and key not in self._prot_to_file:
                        self._prot_to_file[key] = file_idx
                        if preload_ram and self._ram_cache is not None:
                            arr = grp[key][:]
                            if max_len is not None and arr.shape[0] > max_len:
                                arr = arr[:max_len]
                            self._ram_cache[key] = torch.as_tensor(arr)

    def covered_proteins(self) -> set:
        return set(self._prot_to_file.keys())

    def _ensure_open(self) -> None:
        if self._handles is None:
            self._handles = [self._h5py.File(p, "r") for p in self.h5_paths]

    def _load_protein(self, prot_id: str) -> "torch.Tensor":
        if self._ram_cache is not None:
            return self._ram_cache[prot_id].float()
        self._ensure_open()
        assert self._handles is not None
        f = self._handles[self._prot_to_file[prot_id]]
        grp = f["embeddings"] if "embeddings" in f else f
        arr = grp[prot_id][:]
        if self.max_len is not None and arr.shape[0] > self.max_len:
            arr = arr[: self.max_len]
        return self._torch.as_tensor(arr, dtype=self._torch.float32)

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int):
        p1, p2, label = self.pairs[idx]
        if self.random_swap and self._torch.rand(1).item() < 0.5:
            p1, p2 = p2, p1
        return self._load_protein(p1), self._load_protein(p2), float(label)

    def close(self) -> None:
        if self._handles is not None:
            for h in self._handles:
                h.close()
            self._handles = None


def load_residue_h5_store(
    h5_paths: Sequence[Union[str, Path]],
    rice_h5_paths: Optional[Sequence[Union[str, Path]]] = None,
    needed_proteins: Optional[Sequence[str]] = None,
    max_len: Optional[int] = None,
) -> Tuple[Dict[str, "torch.Tensor"], List[int]]:
    """
    Load one or more residue/segment `.h5` caches into a compact `float16` RAM dict.

    Supports fusing multiple backbones (e.g., `esmc_600m_tok64.h5` + `prostt5_tok64.h5`)
    along the feature dimension, clipping sequence length to `min(L_i)` if needed.
    When `rice_h5_paths` is provided, it must align 1-to-1 with `h5_paths`.
    Returns `(residue_dict, modality_dims)` where each tensor has shape `[L, sum(D)]`
    in `torch.float16`.
    """
    import h5py
    import torch

    if not h5_paths:
        raise ValueError("h5_paths must contain at least one HDF5 file.")
    if rice_h5_paths and len(rice_h5_paths) != len(h5_paths):
        raise ValueError(
            f"rice_h5_paths length ({len(rice_h5_paths)}) must match "
            f"h5_paths length ({len(h5_paths)})."
        )

    needed_set = set(needed_proteins) if needed_proteins is not None else None
    per_backbone: List[Dict[str, torch.Tensor]] = []
    modality_dims: List[int] = []

    for idx, ara_path in enumerate(h5_paths):
        d: Dict[str, torch.Tensor] = {}
        files_to_read = [str(ara_path)]
        if rice_h5_paths and rice_h5_paths[idx] and os.path.exists(str(rice_h5_paths[idx])):
            files_to_read.append(str(rice_h5_paths[idx]))

        for fp in files_to_read:
            with h5py.File(fp, "r") as hf:
                grp = hf["embeddings"] if "embeddings" in hf else hf
                keys = grp.keys()
                for key in keys:
                    if needed_set is not None and key not in needed_set:
                        continue
                    if key in d:
                        continue
                    arr = grp[key][:]
                    if max_len is not None and arr.shape[0] > max_len:
                        arr = arr[:max_len]
                    d[key] = torch.as_tensor(arr, dtype=torch.float16)

        if not d:
            raise ValueError(f"Loaded 0 protein embeddings from {files_to_read}")
        sample = next(iter(d.values()))
        modality_dims.append(int(sample.shape[-1]))
        per_backbone.append(d)

    if len(per_backbone) == 1:
        return per_backbone[0], modality_dims

    common = set(per_backbone[0].keys())
    for d in per_backbone[1:]:
        common &= set(d.keys())

    merged: Dict[str, torch.Tensor] = {}
    for prot in sorted(common):
        tensors = [d.pop(prot) for d in per_backbone]
        min_l = min(t.shape[0] for t in tensors)
        merged[prot] = torch.cat([t[:min_l] for t in tensors], dim=-1)
    per_backbone.clear()
    return merged, modality_dims


class ResidueRAMPairDataset:
    """Fast in-RAM dataset for `[L, D]` float16 residue/segment token tensors."""

    def __init__(
        self,
        pairs: List[Tuple[str, str, int]],
        residue_dict: Dict[str, "torch.Tensor"],
        modality_dims: Optional[Sequence[int]] = None,
        random_swap: bool = False,
        modality_dropout: float = 0.0,
    ) -> None:
        import torch

        self._torch = torch
        self.pairs = pairs
        self.residue_dict = residue_dict
        self.modality_dims = list(modality_dims) if modality_dims else None
        self.random_swap = random_swap
        self.modality_dropout = float(modality_dropout)

    def __len__(self) -> int:
        return len(self.pairs)

    def _apply_modality_dropout(
        self, xa: "torch.Tensor", xb: "torch.Tensor"
    ) -> Tuple["torch.Tensor", "torch.Tensor"]:
        if (
            self.modality_dropout <= 0.0
            or not self.modality_dims
            or len(self.modality_dims) < 2
        ):
            return xa, xb
        n_mod = len(self.modality_dims)
        keep = [
            self._torch.rand(1).item() >= self.modality_dropout for _ in range(n_mod)
        ]
        if not any(keep):
            keep[int(self._torch.randint(0, n_mod, (1,)).item())] = True
        if all(keep):
            return xa, xb

        scale = n_mod / float(sum(keep))
        out_a, out_b = [], []
        offset = 0
        for dim, k in zip(self.modality_dims, keep):
            sa = xa[:, offset : offset + dim]
            sb = xb[:, offset : offset + dim]
            if k:
                out_a.append(sa * scale)
                out_b.append(sb * scale)
            else:
                out_a.append(self._torch.zeros_like(sa))
                out_b.append(self._torch.zeros_like(sb))
            offset += dim
        return self._torch.cat(out_a, dim=-1), self._torch.cat(out_b, dim=-1)

    def __getitem__(self, idx: int):
        p1, p2, label = self.pairs[idx]
        if self.random_swap and self._torch.rand(1).item() < 0.5:
            p1, p2 = p2, p1
        xa = self.residue_dict[p1].float()
        xb = self.residue_dict[p2].float()
        if self.modality_dropout > 0.0:
            xa, xb = self._apply_modality_dropout(xa, xb)
        return xa, xb, float(label)


def collate_residue_pairs(batch):
    """Pad variable-length `(x_a [La, D], x_b [Lb, D], label)` samples with boolean masks."""
    import torch

    bsz = len(batch)
    max_la = max(item[0].shape[0] for item in batch)
    max_lb = max(item[1].shape[0] for item in batch)
    dim = batch[0][0].shape[-1]

    xa_pad = torch.zeros((bsz, max_la, dim), dtype=torch.float32)
    xb_pad = torch.zeros((bsz, max_lb, dim), dtype=torch.float32)
    mask_a = torch.zeros((bsz, max_la), dtype=torch.bool)
    mask_b = torch.zeros((bsz, max_lb), dtype=torch.bool)
    labels = torch.zeros((bsz,), dtype=torch.float32)

    for i, (xa, xb, lbl) in enumerate(batch):
        la, lb = xa.shape[0], xb.shape[0]
        xa_pad[i, :la] = xa
        xb_pad[i, :lb] = xb
        mask_a[i, :la] = True
        mask_b[i, :lb] = True
        labels[i] = float(lbl)

    return xa_pad, mask_a, xb_pad, mask_b, labels


def load_pair_prior_h5(
    h5_paths: Union[str, Path, Sequence[Union[str, Path]]],
) -> Tuple[Dict[str, Tuple["torch.Tensor", float]], int]:
    """
    Load one or more compact PPLM pair-prior `.h5` files built by `scripts/extract_pplm_prior.py`.

    Returns `(prior_map, inter_dim)` where `prior_map` maps symmetric canonical keys
    `"A-B"` (and `"B-A"` lookup supported via helper) to `(inter_feat [1320] float16, zs_logit float)`.
    """
    import h5py
    import torch

    if isinstance(h5_paths, (str, Path)):
        paths = [str(h5_paths)]
    else:
        paths = [str(p) for p in h5_paths if p and os.path.exists(str(p))]
    if not paths:
        raise ValueError("No valid pair-prior HDF5 files found.")

    prior_map: Dict[str, Tuple[torch.Tensor, float]] = {}
    inter_dim = 0

    for fp in paths:
        with h5py.File(fp, "r") as hf:
            raw_ids = hf["pair_ids"][:]
            max_inter = hf["max_inter_attn"][:]  # [N, 660]
            mean_inter = hf["mean_inter_attn"][:]  # [N, 660]
            zs_logits = hf["zs_logit"][:]  # [N]

            inter_cat = torch.cat(
                [
                    torch.as_tensor(max_inter, dtype=torch.float16),
                    torch.as_tensor(mean_inter, dtype=torch.float16),
                ],
                dim=-1,
            )
            inter_dim = int(inter_cat.shape[-1])

            for idx, raw_pid in enumerate(raw_ids):
                pid = (
                    raw_pid.decode("utf-8")
                    if isinstance(raw_pid, (bytes, bytearray))
                    else str(raw_pid)
                )
                prior_map[pid] = (inter_cat[idx], float(zs_logits[idx]))

    return prior_map, inter_dim


def lookup_pair_prior(
    prior_map: Dict[str, Tuple["torch.Tensor", float]],
    p1: str,
    p2: str,
) -> Optional[Tuple["torch.Tensor", float]]:
    """Order-invariant lookup for `(p1, p2)` or `(p2, p1)` in a pair-prior dict."""
    val = prior_map.get(f"{p1}-{p2}")
    if val is not None:
        return val
    return prior_map.get(f"{p2}-{p1}")


class UnifiedPairDataset:
    """
    Dataset yielding Phase 2 residue token tensors `(x_a, x_b)` paired with
    PPLM inter-chain attention features, frozen zero-shot logit, and label.
    """

    def __init__(
        self,
        pairs: List[Tuple[str, str, int]],
        residue_dict: Dict[str, "torch.Tensor"],
        prior_map: Optional[Dict[str, Tuple["torch.Tensor", float]]] = None,
        inter_dim: int = 1320,
        modality_dims: Optional[Sequence[int]] = None,
        random_swap: bool = False,
        modality_dropout: float = 0.0,
    ) -> None:
        import torch

        self._torch = torch
        self.pairs = pairs
        self.residue_dict = residue_dict
        self.prior_map = prior_map
        self.inter_dim = int(inter_dim)
        self.modality_dims = list(modality_dims) if modality_dims else None
        self.random_swap = random_swap
        self.modality_dropout = float(modality_dropout)
        self._zero_inter = torch.zeros(self.inter_dim, dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.pairs)

    def _apply_modality_dropout(
        self, xa: "torch.Tensor", xb: "torch.Tensor"
    ) -> Tuple["torch.Tensor", "torch.Tensor"]:
        if (
            self.modality_dropout <= 0.0
            or not self.modality_dims
            or len(self.modality_dims) < 2
        ):
            return xa, xb
        n_mod = len(self.modality_dims)
        keep = [
            self._torch.rand(1).item() >= self.modality_dropout for _ in range(n_mod)
        ]
        if not any(keep):
            keep[int(self._torch.randint(0, n_mod, (1,)).item())] = True
        if all(keep):
            return xa, xb

        scale = n_mod / float(sum(keep))
        out_a, out_b = [], []
        offset = 0
        for dim, k in zip(self.modality_dims, keep):
            sa = xa[:, offset : offset + dim]
            sb = xb[:, offset : offset + dim]
            if k:
                out_a.append(sa * scale)
                out_b.append(sb * scale)
            else:
                out_a.append(self._torch.zeros_like(sa))
                out_b.append(self._torch.zeros_like(sb))
            offset += dim
        return self._torch.cat(out_a, dim=-1), self._torch.cat(out_b, dim=-1)

    def __getitem__(self, idx: int):
        p1, p2, label = self.pairs[idx]
        if self.random_swap and self._torch.rand(1).item() < 0.5:
            p1, p2 = p2, p1
        xa = self.residue_dict[p1].float()
        xb = self.residue_dict[p2].float()
        if self.modality_dropout > 0.0:
            xa, xb = self._apply_modality_dropout(xa, xb)

        if self.prior_map is not None:
            hit = lookup_pair_prior(self.prior_map, p1, p2)
            if hit is not None:
                inter_feat = hit[0].float()
                zs_logit = float(hit[1])
                has_prior = 1.0
            else:
                inter_feat = self._zero_inter
                zs_logit = 0.0
                has_prior = 0.0
        else:
            inter_feat = self._zero_inter
            zs_logit = 0.0
            has_prior = 0.0

        return xa, xb, inter_feat, zs_logit, has_prior, float(label)


def collate_unified_pairs(batch):
    """Pad variable-length unified pair samples with boolean masks and pair priors."""
    import torch

    bsz = len(batch)
    max_la = max(item[0].shape[0] for item in batch)
    max_lb = max(item[1].shape[0] for item in batch)
    dim = batch[0][0].shape[-1]

    xa_pad = torch.zeros((bsz, max_la, dim), dtype=torch.float32)
    xb_pad = torch.zeros((bsz, max_lb, dim), dtype=torch.float32)
    mask_a = torch.zeros((bsz, max_la), dtype=torch.bool)
    mask_b = torch.zeros((bsz, max_lb), dtype=torch.bool)
    inter_feats = torch.stack([item[2] for item in batch], dim=0)
    zs_logits = torch.tensor([item[3] for item in batch], dtype=torch.float32)
    has_prior = torch.tensor([item[4] for item in batch], dtype=torch.float32)
    labels = torch.tensor([item[5] for item in batch], dtype=torch.float32)

    for i, item in enumerate(batch):
        xa, xb = item[0], item[1]
        la, lb = xa.shape[0], xb.shape[0]
        xa_pad[i, :la] = xa
        xb_pad[i, :lb] = xb
        mask_a[i, :la] = True
        mask_b[i, :lb] = True

    return xa_pad, mask_a, xb_pad, mask_b, inter_feats, zs_logits, has_prior, labels
