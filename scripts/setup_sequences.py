#!/usr/bin/env python3
"""
Build and Verify Protein Sequence Lookup Databases (.pkl) for PlantPPI.

Supports:
  1. `build-arabidopsis`: Builds `data/sequences/uniprot_arabidopsis_final.pkl`
     from a UniProt Arabidopsis FASTA or `.tsv.gz` proteome stream, merging
     UniParc and ESMAraPPI secondary-accession rescue files under
     `data/sequences/rescue/` for 100% coverage on DeepAraPPI & ESMAraPPI.
  2. `build-rice`: Builds `data/sequences/uniprot_rice_final.pkl` from a UniProt
     Rice FASTA, merging `data/sequences/rescue/rice_missing.fasta` for 100%
     coverage on DeepAraPPI Rice cross-species transfer.
  3. `verify`: Verifies 100% accession coverage of any `.pkl` database against
     one or more canonical `.tsv` dataset splits.
"""

import argparse
import gzip
import json
import os
import pickle
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple


DEFAULT_ARA_DATASETS = [
    "data/deeparappi/c1_train.tsv",
    "data/deeparappi/c2_test.tsv",
    "data/deeparappi/c3_test.tsv",
    "data/esmarappi/c1_train.tsv",
    "data/esmarappi/c2_test.tsv",
    "data/esmarappi/c3_test.tsv",
]
DEFAULT_RICE_DATASETS = ["data/deeparappi/rice_test.tsv"]


def parse_fasta_entries(fasta_path: str) -> List[Tuple[str, str]]:
    """Parse FASTA records into `(record_id, sequence)` tuples."""
    entries: List[Tuple[str, str]] = []
    cur_id: Optional[str] = None
    cur_seq: List[str] = []
    with open(fasta_path, "r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if cur_id is not None:
                    entries.append((cur_id, "".join(cur_seq)))
                cur_id = line[1:].split()[0]
                cur_seq = []
            else:
                cur_seq.append(line)
        if cur_id is not None:
            entries.append((cur_id, "".join(cur_seq)))
    return entries


def ingest_primary_fasta(fasta_path: str) -> Dict[str, str]:
    """Index primary UniProt FASTA headers (`sp|ACC|NAME`, `tr|ACC|NAME`, or bare IDs)."""
    seq_db: Dict[str, str] = {}
    records = parse_fasta_entries(fasta_path)
    for full_id, seq in records:
        seq_db[full_id] = seq
        match = re.match(r"(?:sp|tr)\|([A-Z0-9]+)\|", full_id)
        if match:
            seq_db[match.group(1)] = seq
        else:
            seq_db[full_id.split()[0]] = seq
    print(f"Parsed {len(records):,} FASTA records -> {len(seq_db):,} lookup keys")
    return seq_db


def ingest_uniprot_stream_tsv(tsv_gz_path: str) -> Dict[str, str]:
    """Ingest a UniProtKB `.tsv` or `.tsv.gz` proteome export (`Entry`, ..., `Sequence`)."""
    opener = gzip.open if tsv_gz_path.endswith(".gz") else open
    seq_db: Dict[str, str] = {}
    with opener(tsv_gz_path, "rt", encoding="utf-8") as f:
        header = f.readline().rstrip("\n").split("\t")
        try:
            entry_idx = header.index("Entry")
            seq_idx = header.index("Sequence")
        except ValueError as exc:
            raise ValueError(
                f"Expected 'Entry' and 'Sequence' columns in {tsv_gz_path}, got {header}"
            ) from exc
        count = 0
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) <= max(entry_idx, seq_idx):
                continue
            acc = parts[entry_idx].strip()
            seq = parts[seq_idx].strip()
            if acc and seq:
                seq_db[acc] = seq
                count += 1
    print(f"Parsed {count:,} UniProt TSV entries -> {len(seq_db):,} lookup keys")
    return seq_db


def ingest_primary_source(input_path: str) -> Dict[str, str]:
    """Dispatch primary proteome ingestion based on file extension."""
    if input_path.endswith((".tsv", ".tsv.gz")):
        return ingest_uniprot_stream_tsv(input_path)
    return ingest_primary_fasta(input_path)


def verify_dataset_coverage(
    seq_db: Dict[str, str],
    dataset_paths: List[str],
    output_missing: Optional[str] = None,
) -> bool:
    """Verify pair and protein coverage of `seq_db` across TSV files."""
    all_ok = True
    all_missing_ids = set()

    for path in dataset_paths:
        if not os.path.exists(path):
            print(f"[SKIP] Dataset not found: {path}")
            continue
        total_pairs = 0
        found_pairs = 0
        missing_ids = set()
        with open(path, "r", encoding="utf-8") as f:
            for idx, raw_line in enumerate(f):
                line = raw_line.strip()
                if not line or line.startswith("#"):
                    continue
                parts = line.split()
                if len(parts) < 2:
                    continue
                if idx == 0 and parts[0] in ("protein_a", "Protein1", "participant_a_id", "protein1"):
                    continue
                p1, p2 = parts[0], parts[1]
                total_pairs += 1
                ok1 = p1 in seq_db or (p1.split("-")[0] in seq_db)
                ok2 = p2 in seq_db or (p2.split("-")[0] in seq_db)
                if ok1 and ok2:
                    found_pairs += 1
                else:
                    if not ok1:
                        missing_ids.add(p1)
                    if not ok2:
                        missing_ids.add(p2)

        pct = (found_pairs / total_pairs * 100.0) if total_pairs else 0.0
        status = "OK" if not missing_ids else "MISSING"
        print(
            f"[{status}] {path}: {found_pairs:,}/{total_pairs:,} pairs ({pct:.2f}%)"
            + (f" | missing IDs: {len(missing_ids)}" if missing_ids else "")
        )
        if missing_ids:
            all_ok = False
            all_missing_ids.update(missing_ids)

    if output_missing and all_missing_ids:
        Path(output_missing).parent.mkdir(parents=True, exist_ok=True)
        with open(output_missing, "w", encoding="utf-8") as f:
            for acc in sorted(all_missing_ids):
                f.write(f"{acc}\n")
        print(f"Saved {len(all_missing_ids)} missing IDs to {output_missing}")

    return all_ok


def build_arabidopsis(args: argparse.Namespace) -> None:
    """Build Arabidopsis sequence DB with UniParc & ESMAraPPI rescue merges."""
    seq_db = ingest_primary_source(args.input)

    if os.path.exists(args.uniparc_fasta) and os.path.exists(args.uniparc_mapping):
        with open(args.uniparc_mapping, "r", encoding="utf-8") as f:
            id_mapping = json.load(f)
        uniparc_seqs = dict(parse_fasta_entries(args.uniparc_fasta))
        merged = 0
        for orig_id, upi_id in id_mapping.items():
            if upi_id in uniparc_seqs:
                seq_db[orig_id] = uniparc_seqs[upi_id]
                seq_db[upi_id] = uniparc_seqs[upi_id]
                merged += 1
        print(f"Merged {merged:,} Arabidopsis UniParc rescue entries")

    if os.path.exists(args.esmarappi_fasta):
        esm_count = 0
        for raw_id, seq in parse_fasta_entries(args.esmarappi_fasta):
            acc = raw_id.split("|")[1] if "|" in raw_id else raw_id.split()[0]
            seq_db[acc] = seq
            esm_count += 1
        print(f"Merged {esm_count:,} ESMAraPPI secondary-accession entries")

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        pickle.dump(seq_db, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"Saved Arabidopsis sequence DB ({len(seq_db):,} keys) to {out_path}")

    if args.verify:
        verify_dataset_coverage(seq_db, args.verify)


def build_rice(args: argparse.Namespace) -> None:
    """Build Rice sequence DB with Rice UniParc rescue merge."""
    seq_db = ingest_primary_source(args.input)

    if os.path.exists(args.rice_fasta):
        fasta_records = parse_fasta_entries(args.rice_fasta)
        for upi_id, seq in fasta_records:
            seq_db[upi_id] = seq

        merged = 0
        if os.path.exists(args.rice_mapping):
            with open(args.rice_mapping, "r", encoding="utf-8") as f:
                rice_map = json.load(f)
            upi_dict = dict(fasta_records)
            for orig_id, upi_id in rice_map.items():
                if upi_id in upi_dict:
                    seq_db[orig_id] = upi_dict[upi_id]
                    merged += 1
        elif os.path.exists(args.rice_missing_ids):
            with open(args.rice_missing_ids, "r", encoding="utf-8") as f:
                missing_ids = [line.strip() for line in f if line.strip()]
            for orig_id, (_, seq) in zip(missing_ids, fasta_records):
                seq_db[orig_id] = seq
                merged += 1
        print(f"Merged {merged:,} Rice UniParc rescue entries")

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        pickle.dump(seq_db, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"Saved Rice sequence DB ({len(seq_db):,} keys) to {out_path}")

    if args.verify:
        verify_dataset_coverage(seq_db, args.verify)


def verify_cmd(args: argparse.Namespace) -> None:
    """Load an existing `.pkl` DB and check coverage on dataset TSVs."""
    with open(args.seq_db, "rb") as f:
        seq_db = pickle.load(f)
    print(f"Loaded {len(seq_db):,} lookup keys from {args.seq_db}")
    ok = verify_dataset_coverage(seq_db, args.datasets, args.output_missing)
    if not ok and args.strict:
        sys.exit(1)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build and verify sequence lookup databases for PlantPPI"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_ara = sub.add_parser("build-arabidopsis", help="Build Arabidopsis sequence DB (.pkl)")
    p_ara.add_argument(
        "--input",
        required=True,
        help="Path to primary UniProt Arabidopsis FASTA or .tsv.gz stream",
    )
    p_ara.add_argument(
        "--uniparc_fasta",
        default="data/sequences/rescue/arabidopsis_uniparc_348.fasta",
    )
    p_ara.add_argument(
        "--uniparc_mapping",
        default="data/sequences/rescue/arabidopsis_uniparc_mapping.json",
    )
    p_ara.add_argument(
        "--esmarappi_fasta",
        default="data/sequences/rescue/esmarappi_missing.fasta",
    )
    p_ara.add_argument(
        "--output",
        default="data/sequences/uniprot_arabidopsis_final.pkl",
    )
    p_ara.add_argument(
        "--verify",
        nargs="*",
        default=DEFAULT_ARA_DATASETS,
        help="Dataset TSVs to verify coverage against after building",
    )
    p_ara.set_defaults(func=build_arabidopsis)

    p_rice = sub.add_parser("build-rice", help="Build Rice sequence DB (.pkl)")
    p_rice.add_argument(
        "--input",
        required=True,
        help="Path to primary UniProt Rice FASTA or .tsv.gz stream",
    )
    p_rice.add_argument(
        "--rice_fasta",
        default="data/sequences/rescue/rice_missing.fasta",
    )
    p_rice.add_argument(
        "--rice_mapping",
        default="data/sequences/rescue/rice_uniparc_mapping.json",
    )
    p_rice.add_argument(
        "--rice_missing_ids",
        default="data/sequences/rescue/rice_missing_ids.txt",
    )
    p_rice.add_argument(
        "--output",
        default="data/sequences/uniprot_rice_final.pkl",
    )
    p_rice.add_argument(
        "--verify",
        nargs="*",
        default=DEFAULT_RICE_DATASETS,
        help="Dataset TSVs to verify coverage against after building",
    )
    p_rice.set_defaults(func=build_rice)

    p_ver = sub.add_parser("verify", help="Verify coverage of an existing sequence DB (.pkl)")
    p_ver.add_argument("--seq_db", required=True, help="Path to sequence .pkl dictionary")
    p_ver.add_argument("--datasets", nargs="+", required=True, help="TSV dataset paths")
    p_ver.add_argument("--output_missing", default=None, help="Optional output file for missing IDs")
    p_ver.add_argument("--strict", action="store_true", help="Exit non-zero if any IDs are missing")
    p_ver.set_defaults(func=verify_cmd)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
