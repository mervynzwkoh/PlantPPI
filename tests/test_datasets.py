"""Verify canonical DeepAraPPI/ESMAraPPI datasets and sequence rescue assets."""

from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parent.parent

EXPECTED_DATASETS = [
    ("data/deeparappi/c1_train.tsv", 31284, 2844, 28440),
    ("data/deeparappi/c2_test.tsv", 66055, 6005, 60050),
    ("data/deeparappi/c3_test.tsv", 33099, 3009, 30090),
    ("data/deeparappi/rice_test.tsv", 6721, 611, 6110),
    ("data/esmarappi/c1_train.tsv", 38709, 3519, 35190),
    ("data/esmarappi/c2_test.tsv", 37444, 3404, 34040),
    ("data/esmarappi/c3_test.tsv", 8866, 806, 8060),
]

EXPECTED_RESCUE_FILES = [
    "data/sequences/rescue/arabidopsis_missing_ids.txt",
    "data/sequences/rescue/arabidopsis_uniparc_348.fasta",
    "data/sequences/rescue/arabidopsis_uniparc_mapping.json",
    "data/sequences/rescue/esmarappi_missing_ids.txt",
    "data/sequences/rescue/esmarappi_missing.fasta",
    "data/sequences/rescue/rice_missing_ids.txt",
    "data/sequences/rescue/rice_missing.fasta",
    "data/sequences/rescue/rice_uniparc_mapping.json",
]


@pytest.mark.parametrize("rel_path,total,exp_pos,exp_neg", EXPECTED_DATASETS)
def test_canonical_dataset_integrity(rel_path, total, exp_pos, exp_neg):
    path = ROOT / rel_path
    assert path.exists(), f"Missing dataset: {path}"
    with open(path, "r", encoding="utf-8") as f:
        header = f.readline().rstrip("\n")
        assert header == "protein_a\tprotein_b\tlabel", f"Bad header in {rel_path}: {header!r}"
        rows = 0
        pos = 0
        neg = 0
        for line in f:
            parts = line.rstrip("\n").split("\t")
            assert len(parts) == 3, f"Expected 3 columns in {rel_path}: {line!r}"
            assert parts[0] and parts[1], f"Blank protein ID in {rel_path}"
            assert parts[2] in ("0", "1"), f"Non-binary label in {rel_path}: {parts[2]!r}"
            rows += 1
            if parts[2] == "1":
                pos += 1
            else:
                neg += 1
    assert rows == total
    assert pos == exp_pos
    assert neg == exp_neg


@pytest.mark.parametrize("rel_path", EXPECTED_RESCUE_FILES)
def test_rescue_files_exist_and_nonempty(rel_path):
    path = ROOT / rel_path
    assert path.exists(), f"Missing rescue file: {path}"
    assert path.stat().st_size > 0, f"Empty rescue file: {path}"


def test_reference_paper_pdfs_exist():
    for name in ("DeepAraPPI.pdf", "ESMAraPPI.pdf", "ARACoFusion.pdf"):
        pdf = ROOT / "docs" / "papers" / name
        assert pdf.exists(), f"Missing reference PDF: {pdf}"
        assert pdf.stat().st_size > 0
