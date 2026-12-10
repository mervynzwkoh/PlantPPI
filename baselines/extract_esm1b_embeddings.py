#!/usr/bin/env python3
"""
Extract Single-Chain ESM-1b (esm1b_t33_650M_UR50S) Embeddings for PlantPPI Baselines.

Shared feature extraction script for ESMAraPPI (Zhou et al., 2023),
ARACoFusion (Sarkar & Sarkar, 2026), and custom embedding-based architectures.

  - Loads frozen ESM-1b (esm1b_t33_650M_UR50S, 33 layers, 650M params).
  - Truncates sequences > 1022 residues to 1022 (max positional length 1024 with <cls>/<eos>).
  - Extracts layer 33 residue embeddings [1 : L+1] and mean-pools across L -> R^{1280}.
  - Saves {protein_id: torch.Tensor(1280, dtype=torch.float32)} to a single .pkl file.
"""

import argparse
import os
import pickle
import sys
import time

import torch


DEFAULT_DATASETS = [
    "data/deeparappi/c1_train.tsv",
    "data/deeparappi/c2_test.tsv",
    "data/deeparappi/c3_test.tsv",
    "data/esmarappi/c1_train.tsv",
    "data/esmarappi/c2_test.tsv",
    "data/esmarappi/c3_test.tsv",
]
DEFAULT_SEQ_DB = "data/sequences/uniprot_arabidopsis_final.pkl"
DEFAULT_OUTPUT = "features/baselines/esm1b_t33_650M_UR50S_ara.pkl"


def load_fasta_dict(fasta_path):
    """Parse a FASTA file into {record_id: sequence}."""
    seqs = {}
    if not fasta_path or not os.path.exists(fasta_path):
        return seqs
    cur_id, cur_seq = None, []
    with open(fasta_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if cur_id:
                    seqs[cur_id] = "".join(cur_seq)
                cur_id = line[1:].split()[0]
                cur_seq = []
            else:
                cur_seq.append(line)
        if cur_id:
            seqs[cur_id] = "".join(cur_seq)
    return seqs


def collect_unique_proteins(tsv_paths):
    """Collect all unique protein IDs from benchmark TSV files."""
    proteins = set()
    for path in tsv_paths:
        if not os.path.exists(path):
            print(f"  WARNING: Dataset file not found, skipping: {path}")
            continue
        with open(path, "r", encoding="utf-8") as f:
            for i, line in enumerate(f):
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                parts = line.split()
                if len(parts) < 2:
                    continue
                if i == 0 and (
                    parts[0] in ("protein_a", "Protein1", "participant_a_id", "protein1")
                    or (len(parts) >= 3 and parts[2].lower() == "label")
                ):
                    continue
                proteins.add(parts[0])
                proteins.add(parts[1])
    return sorted(proteins)


def load_esm1b_model(device, weights_path=None):
    """Load frozen esm1b_t33_650M_UR50S model and alphabet."""
    try:
        import esm
    except ImportError:
        print(
            "ERROR: fair-esm (`import esm`) is not installed. "
            "Install with `pip install fair-esm`."
        )
        sys.exit(1)

    print("Loading ESM-1b (esm1b_t33_650M_UR50S)...")
    if weights_path and os.path.exists(weights_path):
        model, alphabet = esm.pretrained.load_model_and_alphabet_local(weights_path)
    else:
        model, alphabet = esm.pretrained.esm1b_t33_650M_UR50S()

    model.to(device)
    model.eval()
    batch_converter = alphabet.get_batch_converter()
    return model, batch_converter


def main():
    parser = argparse.ArgumentParser(
        description="Extract ESM-1b 1280-d mean-pooled embeddings for PlantPPI proteins"
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=DEFAULT_DATASETS,
        help="List of benchmark TSV files (defaults to DeepAraPPI & ESMAraPPI Arabidopsis splits)",
    )
    parser.add_argument(
        "--seq_db",
        default=DEFAULT_SEQ_DB,
        help="Path to pickled sequence dictionary (default: data/sequences/uniprot_arabidopsis_final.pkl)",
    )
    parser.add_argument(
        "--aux_fasta",
        default=None,
        help="Optional auxiliary FASTA file to merge into sequence lookup",
    )
    parser.add_argument(
        "--output",
        default=DEFAULT_OUTPUT,
        help="Output .pkl path for {protein_id: torch.Tensor(1280)}",
    )
    parser.add_argument(
        "--esm_weights",
        default=None,
        help="Optional local path to esm1b_t33_650M_UR50S.pt",
    )
    parser.add_argument(
        "--max_seq_len",
        type=int,
        default=1022,
        help="Maximum sequence length before truncation (ESM-1b limit: 1022)",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=16,
        help="Number of sequences per forward batch",
    )
    parser.add_argument("--gpu_id", type=int, default=0, help="GPU device ID")
    parser.add_argument(
        "--resume",
        action="store_true",
        default=False,
        help="Resume from existing output .pkl if present",
    )
    args = parser.parse_args()

    print("Scanning benchmark datasets:")
    for p in args.datasets:
        print(f"  - {p}")
    unique_proteins = collect_unique_proteins(args.datasets)
    print(f"Total unique proteins required: {len(unique_proteins):,}")

    seq_db = {}
    if args.seq_db and os.path.exists(args.seq_db):
        print(f"Loading sequence DB: {args.seq_db}")
        with open(args.seq_db, "rb") as f:
            seq_db.update(pickle.load(f))
        print(f"  Loaded {len(seq_db):,} sequences from seq_db")

    if args.aux_fasta and os.path.exists(args.aux_fasta):
        aux_seqs = load_fasta_dict(args.aux_fasta)
        seq_db.update(aux_seqs)
        print(
            f"  Merged {len(aux_seqs):,} sequences from {args.aux_fasta} "
            f"(total DB size: {len(seq_db):,})"
        )

    missing_prots = [p for p in unique_proteins if p not in seq_db]
    if missing_prots:
        print(
            f"WARNING: {len(missing_prots)} proteins missing from sequence DB: "
            f"{missing_prots[:10]}"
        )
    else:
        print("100.00% sequence coverage verified for all unique proteins!")

    embedding_dict = {}
    if args.resume and os.path.exists(args.output):
        with open(args.output, "rb") as f:
            embedding_dict = pickle.load(f)
        print(f"Resumed {len(embedding_dict):,} existing embeddings from {args.output}")

    to_extract = [
        (p, seq_db[p][: args.max_seq_len])
        for p in unique_proteins
        if p in seq_db and p not in embedding_dict
    ]
    print(f"Proteins remaining to extract: {len(to_extract):,}")

    if to_extract:
        device = torch.device(
            f"cuda:{args.gpu_id}" if torch.cuda.is_available() else "cpu"
        )
        print(f"Using device: {device}")
        model, batch_converter = load_esm1b_model(device, args.esm_weights)

        to_extract.sort(key=lambda x: len(x[1]))

        start_time = time.time()
        processed = 0
        for start_idx in range(0, len(to_extract), args.batch_size):
            batch = to_extract[start_idx : start_idx + args.batch_size]
            _, _, toks = batch_converter(batch)
            toks = toks.to(device)

            with torch.no_grad():
                out = model(toks, repr_layers=[33], return_contacts=False)
                reps = out["representations"][33]

                for i, (prot_id, seq_str) in enumerate(batch):
                    seq_len = len(seq_str)
                    mean_emb = reps[i, 1 : seq_len + 1].mean(dim=0).detach().cpu().float()
                    embedding_dict[prot_id] = mean_emb

            processed += len(batch)
            if processed % 500 == 0 or processed == len(to_extract):
                elapsed = time.time() - start_time
                rate = processed / max(0.1, elapsed)
                print(
                    f"  Extracted {processed:,}/{len(to_extract):,} proteins "
                    f"({rate:.1f} prots/sec)"
                )

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "wb") as f:
        pickle.dump(embedding_dict, f, protocol=pickle.HIGHEST_PROTOCOL)

    size_mb = os.path.getsize(args.output) / (1024 * 1024)
    print(
        f"Saved {len(embedding_dict):,} ESM-1b embeddings to {args.output} ({size_mb:.2f} MB)"
    )


if __name__ == "__main__":
    main()
