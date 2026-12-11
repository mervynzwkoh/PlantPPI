#!/usr/bin/env python3
"""
Unified Multi-Backbone PLM Feature Extractor for PlantPPI.

Extracts single-protein embeddings in a single GPU pass for all unique proteins
in the specified benchmark TSVs, supporting:
  - `esm2_650m`: facebook/esm2_t33_650M_UR50D (1280-d, RoPE, supports >1022 aa)
  - `prostt5`:   Rostlab/ProstT5 encoder (1024-d, structure-aware AA<->3Di)
  - `esmc_600m`: EvolutionaryScale ESM-C 600M (1152-d, optional `esm` SDK)
  - `esm1b`:     fair-esm esm1b_t33_650M_UR50S (1280-d, max 1022 aa)

Produces:
  1. Multi-stat pooled `.pkl`: `{protein_id: {"mean": Tensor(D), "max": Tensor(D), "std": Tensor(D)}}`
  2. Optional segment/residue HDF5 (`--h5_output`): `embeddings/<protein_id>` as `float16`
     with `lzf` compression (either adaptive segment-pooled `K` tokens via `--pool_tokens 64`
     or raw residue tokens via `--pool_tokens 0`).

Offline HPC Usage (NSCC ASPIRE 2A):
  Pre-download weights on the login node via `bash hpc/setup_hpc_cache.sh`, then pass
  `--local_files_only` on compute nodes.
"""

import argparse
import os
import pickle
import re
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from utils.data import load_pairs, load_sequence_db, resolve_sequence  # noqa: E402


DEFAULT_ARABIDOPSIS_DATASETS = [
    "data/deeparappi/c1_train.tsv",
    "data/deeparappi/c2_test.tsv",
    "data/deeparappi/c3_test.tsv",
    "data/esmarappi/c1_train.tsv",
    "data/esmarappi/c2_test.tsv",
    "data/esmarappi/c3_test.tsv",
]

DEFAULT_RICE_DATASETS = [
    "data/deeparappi/rice_test.tsv",
]


def collect_unique_proteins(tsv_paths: List[str]) -> List[str]:
    proteins = set()
    for path in tsv_paths:
        if not os.path.exists(path):
            print(f"  WARNING: Dataset file not found, skipping: {path}")
            continue
        for p1, p2, _ in load_pairs(path):
            proteins.add(p1)
            proteins.add(p2)
    return sorted(proteins)


def clean_sequence(seq: str, max_len: int) -> str:
    seq = re.sub(r"\s+", "", seq).upper()
    seq = re.sub(r"[UZOB]", "X", seq)
    return seq[:max_len]


def pool_residue_tensor(
    reps: torch.Tensor, pool_tokens: int
) -> Tuple[Dict[str, torch.Tensor], np.ndarray]:
    """
    Compute pooled summary stats (`mean`, `max`, `std`) and optional segment tokens.

    Args:
        reps: `[L, D]` float32 tensor on CPU or GPU for a single protein (no special tokens).
        pool_tokens: If `> 0` and `L > pool_tokens`, adaptively average-pool to `[pool_tokens, D]`.
    """
    reps_f32 = reps.float()
    mean_v = reps_f32.mean(dim=0).cpu()
    max_v = reps_f32.amax(dim=0).cpu()
    std_v = (
        reps_f32.std(dim=0, unbiased=False).cpu()
        if reps_f32.shape[0] > 1
        else torch.zeros_like(mean_v)
    )
    pooled_stats = {"mean": mean_v, "max": max_v, "std": std_v}

    if pool_tokens > 0 and reps_f32.shape[0] > pool_tokens:
        # [1, D, L] -> [1, D, K] -> [K, D]
        seg = (
            F.adaptive_avg_pool1d(
                reps_f32.transpose(0, 1).unsqueeze(0), output_size=pool_tokens
            )
            .squeeze(0)
            .transpose(0, 1)
        )
    else:
        seg = reps_f32

    seg_fp16 = seg.detach().cpu().to(torch.float16).numpy()
    return pooled_stats, seg_fp16


def get_autocast_dtype(amp_dtype: str, device: torch.device) -> Optional[torch.dtype]:
    if device.type != "cuda":
        return None
    if amp_dtype == "bf16":
        return torch.bfloat16
    if amp_dtype == "fp16":
        return torch.float16
    return None


class ESM2Extractor:
    """HuggingFace facebook/esm2_t33_650M_UR50D extractor."""

    def __init__(
        self,
        device: torch.device,
        model_id: str = "facebook/esm2_t33_650M_UR50D",
        cache_dir: Optional[str] = None,
        local_files_only: bool = False,
        amp_dtype: str = "bf16",
    ) -> None:
        from transformers import AutoModel, AutoTokenizer

        self.device = device
        self.dtype = get_autocast_dtype(amp_dtype, device)
        print(f"Loading ESM-2 ({model_id}, local_files_only={local_files_only})...")
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_id, cache_dir=cache_dir, local_files_only=local_files_only
        )
        self.model = AutoModel.from_pretrained(
            model_id, cache_dir=cache_dir, local_files_only=local_files_only
        )
        self.model.to(device)
        self.model.eval()

    @torch.no_grad()
    def extract_batch(self, batch: List[Tuple[str, str]]) -> List[Tuple[str, torch.Tensor]]:
        seqs = [s for _, s in batch]
        enc = self.tokenizer(
            seqs,
            return_tensors="pt",
            padding=True,
            truncation=False,
            add_special_tokens=True,
        ).to(self.device)
        if self.dtype is not None:
            with torch.amp.autocast(device_type="cuda", dtype=self.dtype):
                out = self.model(**enc)
        else:
            out = self.model(**enc)
        hidden = out.last_hidden_state  # [B, L_tok, 1280]
        results = []
        for i, (prot_id, seq_str) in enumerate(batch):
            L = len(seq_str)
            # Strip leading <cls> at index 0; take [1 : 1 + L]
            results.append((prot_id, hidden[i, 1 : 1 + L].detach()))
        return results


class ProstT5Extractor:
    """HuggingFace Rostlab/ProstT5 structure-aware AA->3Di encoder extractor."""

    def __init__(
        self,
        device: torch.device,
        model_id: str = "Rostlab/ProstT5",
        cache_dir: Optional[str] = None,
        local_files_only: bool = False,
        amp_dtype: str = "bf16",
    ) -> None:
        from transformers import T5EncoderModel, T5Tokenizer

        self.device = device
        self.dtype = get_autocast_dtype(amp_dtype, device)
        print(f"Loading ProstT5 ({model_id}, local_files_only={local_files_only})...")
        self.tokenizer = T5Tokenizer.from_pretrained(
            model_id,
            do_lower_case=False,
            cache_dir=cache_dir,
            local_files_only=local_files_only,
        )
        self.model = T5EncoderModel.from_pretrained(
            model_id, cache_dir=cache_dir, local_files_only=local_files_only
        )
        if device.type == "cuda" and self.dtype in (torch.float16, torch.bfloat16):
            self.model.to(device=device, dtype=self.dtype)
        else:
            self.model.to(device)
        self.model.eval()

    @torch.no_grad()
    def extract_batch(self, batch: List[Tuple[str, str]]) -> List[Tuple[str, torch.Tensor]]:
        # ProstT5 expects space-separated uppercase AA prefixed with `<AA2fold>`
        formatted = ["<AA2fold> " + " ".join(list(seq)) for _, seq in batch]
        enc = self.tokenizer(
            formatted,
            add_special_tokens=True,
            padding="longest",
            return_tensors="pt",
        ).to(self.device)

        if self.dtype is not None:
            with torch.amp.autocast(device_type="cuda", dtype=self.dtype):
                out = self.model(
                    input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]
                )
        else:
            out = self.model(
                input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]
            )

        hidden = out.last_hidden_state  # [B, 1 + L + 1, 1024]
        results = []
        for i, (prot_id, seq_str) in enumerate(batch):
            L = len(seq_str)
            # Token 0 is `<AA2fold>`, tokens [1 : 1 + L] are the amino acid residues
            results.append((prot_id, hidden[i, 1 : 1 + L].detach()))
        return results


class ESMCExtractor:
    """EvolutionaryScale ESM-C 600M extractor (requires `esm` SDK)."""

    def __init__(
        self,
        device: torch.device,
        model_id: str = "esmc_600m",
        amp_dtype: str = "bf16",
    ) -> None:
        from esm.models.esmc import ESMC
        from esm.sdk.api import ESMProtein, LogitsConfig

        self.device = device
        self.dtype = get_autocast_dtype(amp_dtype, device)
        self._ESMProtein = ESMProtein
        self._LogitsConfig = LogitsConfig
        print(f"Loading ESM-C ({model_id})...")
        self.model = ESMC.from_pretrained(model_id).to(device)
        self.model.eval()

    @torch.no_grad()
    def extract_batch(self, batch: List[Tuple[str, str]]) -> List[Tuple[str, torch.Tensor]]:
        results = []
        for prot_id, seq_str in batch:
            protein = self._ESMProtein(sequence=seq_str)
            protein_tensor = self.model.encode(protein)
            out = self.model.logits(
                protein_tensor,
                self._LogitsConfig(sequence=True, return_embeddings=True),
            )
            emb = out.embeddings.squeeze(0)  # [L + 2, D]
            L = len(seq_str)
            results.append((prot_id, emb[1 : 1 + L].detach()))
        return results


class ESM1bExtractor:
    """Legacy fair-esm ESM-1b extractor for controlled baseline comparison."""

    def __init__(
        self,
        device: torch.device,
        weights_path: Optional[str] = None,
    ) -> None:
        import esm

        self.device = device
        print("Loading ESM-1b (esm1b_t33_650M_UR50S)...")
        if weights_path and os.path.exists(weights_path):
            model, alphabet = esm.pretrained.load_model_and_alphabet_local(weights_path)
        else:
            model, alphabet = esm.pretrained.esm1b_t33_650M_UR50S()
        self.model = model.to(device).eval()
        self.batch_converter = alphabet.get_batch_converter()

    @torch.no_grad()
    def extract_batch(self, batch: List[Tuple[str, str]]) -> List[Tuple[str, torch.Tensor]]:
        clipped = [(pid, s[:1022]) for pid, s in batch]
        _, _, toks = self.batch_converter(clipped)
        toks = toks.to(self.device)
        out = self.model(toks, repr_layers=[33], return_contacts=False)
        reps = out["representations"][33]
        results = []
        for i, (prot_id, seq_str) in enumerate(clipped):
            L = len(seq_str)
            results.append((prot_id, reps[i, 1 : 1 + L].detach()))
        return results


def build_extractor(args, device: torch.device):
    name = args.backbone.lower()
    if name == "esm2_650m":
        return ESM2Extractor(
            device=device,
            model_id=args.model_id or "facebook/esm2_t33_650M_UR50D",
            cache_dir=args.cache_dir,
            local_files_only=args.local_files_only,
            amp_dtype=args.amp_dtype,
        )
    if name == "prostt5":
        return ProstT5Extractor(
            device=device,
            model_id=args.model_id or "Rostlab/ProstT5",
            cache_dir=args.cache_dir,
            local_files_only=args.local_files_only,
            amp_dtype=args.amp_dtype,
        )
    if name == "esmc_600m":
        return ESMCExtractor(
            device=device,
            model_id=args.model_id or "esmc_600m",
            amp_dtype=args.amp_dtype,
        )
    if name == "esm1b":
        return ESM1bExtractor(device=device, weights_path=args.model_id)
    raise ValueError(
        f"Unsupported backbone '{args.backbone}'. "
        "Choose from: esm2_650m, prostt5, esmc_600m, esm1b"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract multi-stat pooled .pkl and segment/residue HDF5 PLM features"
    )
    parser.add_argument(
        "--backbone",
        required=True,
        choices=["esm2_650m", "prostt5", "esmc_600m", "esm1b"],
        help="PLM backbone to extract",
    )
    parser.add_argument(
        "--species",
        default="arabidopsis",
        choices=["arabidopsis", "rice", "custom"],
        help="Preset dataset/seq_db bundle or 'custom'",
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=None,
        help="Benchmark TSV files to scan for unique protein IDs",
    )
    parser.add_argument(
        "--seq_db",
        default=None,
        help="Pickled {protein_id: sequence} lookup path",
    )
    parser.add_argument(
        "--pooled_output",
        required=True,
        help="Output .pkl path for {protein_id: {mean, max, std}}",
    )
    parser.add_argument(
        "--h5_output",
        default=None,
        help="Optional output .h5 path for float16 segment/residue embeddings",
    )
    parser.add_argument(
        "--pool_tokens",
        type=int,
        default=64,
        help="Adaptive segment tokens per protein for HDF5 (0 = raw residues up to max_seq_len)",
    )
    parser.add_argument(
        "--max_seq_len",
        type=int,
        default=1536,
        help="Maximum sequence length before truncation (ESM-1b is capped at 1022)",
    )
    parser.add_argument("--batch_size", type=int, default=8, help="Batch size")
    parser.add_argument("--gpu_id", type=int, default=0, help="CUDA device ID")
    parser.add_argument(
        "--amp_dtype",
        default="bf16",
        choices=["bf16", "fp16", "fp32"],
        help="Mixed precision mode on CUDA",
    )
    parser.add_argument(
        "--model_id",
        default=None,
        help="Optional HuggingFace repo/local path override for the backbone",
    )
    parser.add_argument(
        "--cache_dir",
        default=None,
        help="Optional HuggingFace cache directory",
    )
    parser.add_argument(
        "--local_files_only",
        action="store_true",
        default=False,
        help="Enforce offline local cache only (recommended on NSCC compute nodes)",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        default=False,
        help="Resume from existing pooled_output / h5_output files",
    )
    args = parser.parse_args()

    if args.datasets is None:
        args.datasets = (
            DEFAULT_RICE_DATASETS
            if args.species == "rice"
            else DEFAULT_ARABIDOPSIS_DATASETS
        )
    if args.seq_db is None:
        args.seq_db = (
            "data/sequences/uniprot_rice_final.pkl"
            if args.species == "rice"
            else "data/sequences/uniprot_arabidopsis_final.pkl"
        )

    max_len = min(args.max_seq_len, 1022) if args.backbone == "esm1b" else args.max_seq_len

    print(f"=== PlantPPI PLM Extraction: {args.backbone} ({args.species}) ===")
    unique_proteins = collect_unique_proteins(args.datasets)
    print(f"Unique proteins required: {len(unique_proteins):,}")

    seq_db = load_sequence_db(args.seq_db)
    resolved: Dict[str, str] = {}
    missing: List[str] = []
    for p in unique_proteins:
        s = resolve_sequence(p, seq_db)
        if s is None:
            missing.append(p)
        else:
            resolved[p] = clean_sequence(s, max_len=max_len)

    if missing:
        print(f"WARNING: {len(missing)} proteins missing sequences (first 10): {missing[:10]}")
    else:
        print("100.00% sequence coverage verified!")

    pooled_dict: Dict[str, Dict[str, torch.Tensor]] = {}
    if args.resume and os.path.exists(args.pooled_output):
        with open(args.pooled_output, "rb") as f:
            pooled_dict = pickle.load(f)
        print(f"Resumed {len(pooled_dict):,} proteins from {args.pooled_output}")

    existing_h5_keys = set()
    if args.h5_output:
        import h5py

        os.makedirs(os.path.dirname(os.path.abspath(args.h5_output)), exist_ok=True)
        if args.resume and os.path.exists(args.h5_output):
            with h5py.File(args.h5_output, "r") as hf:
                if "embeddings" in hf:
                    existing_h5_keys = set(hf["embeddings"].keys())
            print(f"Resumed {len(existing_h5_keys):,} proteins from {args.h5_output}")

    to_extract = [
        (p, resolved[p])
        for p in sorted(resolved.keys())
        if (p not in pooled_dict) or (args.h5_output and p not in existing_h5_keys)
    ]
    print(f"Proteins remaining to extract: {len(to_extract):,}")

    if to_extract:
        device = torch.device(
            f"cuda:{args.gpu_id}" if torch.cuda.is_available() else "cpu"
        )
        print(f"Using device: {device} | pool_tokens={args.pool_tokens} | max_len={max_len}")
        extractor = build_extractor(args, device)

        # Sort shortest -> longest to minimize padding overhead
        to_extract.sort(key=lambda item: len(item[1]))

        h5_handle = None
        h5_group = None
        if args.h5_output:
            import h5py

            mode = "a" if args.resume else "w"
            h5_handle = h5py.File(args.h5_output, mode)
            h5_group = h5_handle.require_group("embeddings")
            h5_handle.attrs["backbone"] = args.backbone
            h5_handle.attrs["pool_tokens"] = args.pool_tokens
            h5_handle.attrs["max_seq_len"] = max_len

        start_time = time.time()
        processed = 0
        try:
            for idx in range(0, len(to_extract), args.batch_size):
                batch = to_extract[idx : idx + args.batch_size]
                batch_reps = extractor.extract_batch(batch)
                for (prot_id, reps), (_, seq_str) in zip(batch_reps, batch):
                    pooled_stats, seg_fp16 = pool_residue_tensor(reps, args.pool_tokens)
                    pooled_dict[prot_id] = pooled_stats
                    if h5_group is not None and prot_id not in h5_group:
                        ds = h5_group.create_dataset(
                            prot_id, data=seg_fp16, compression="lzf"
                        )
                        ds.attrs["orig_len"] = len(seq_str)

                processed += len(batch)
                if processed % 500 == 0 or processed == len(to_extract):
                    elapsed = time.time() - start_time
                    rate = processed / max(0.1, elapsed)
                    print(
                        f"  Extracted {processed:,}/{len(to_extract):,} proteins "
                        f"({rate:.1f} prots/sec)"
                    )
        finally:
            if h5_handle is not None:
                h5_handle.close()

    os.makedirs(os.path.dirname(os.path.abspath(args.pooled_output)), exist_ok=True)
    with open(args.pooled_output, "wb") as f:
        pickle.dump(pooled_dict, f, protocol=pickle.HIGHEST_PROTOCOL)
    size_mb = os.path.getsize(args.pooled_output) / (1024 * 1024)
    print(
        f"Saved {len(pooled_dict):,} pooled embeddings to {args.pooled_output} ({size_mb:.2f} MB)"
    )
    if args.h5_output and os.path.exists(args.h5_output):
        h5_gb = os.path.getsize(args.h5_output) / (1024**3)
        print(f"Saved HDF5 token cache to {args.h5_output} ({h5_gb:.2f} GB)")


if __name__ == "__main__":
    main()
