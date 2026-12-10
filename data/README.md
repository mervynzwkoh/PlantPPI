# PlantPPI Benchmark Datasets

This directory contains only the final, ready-to-train **DeepAraPPI** and **ESMAraPPI** benchmark splits and the minimal sequence-rescue assets needed for 100% UniProt accession coverage.

---

## Canonical TSV Format

All dataset splits share a uniform 3-column tab-separated schema with UNIX (`LF`) line endings:

```tsv
protein_a	protein_b	label
Q9FHY1	Q9LP46	1
```

where `label` is `1` (positive interaction) or `0` (negative non-interaction).

---

## Benchmark Splits

### 1. DeepAraPPI (`data/deeparappi/`)
*Reference: Zheng et al., The Plant Journal 2023 (`docs/papers/DeepAraPPI.pdf`)*

| Split File | Species | Positives | Negatives | Total Pairs | Ratio | Evaluation Setting |
| :--- | :--- | ---: | ---: | ---: | :---: | :--- |
| `c1_train.tsv` | *Arabidopsis thaliana* | 2,844 | 28,440 | **31,284** | 1:10 | Training partition (C1) |
| `c2_test.tsv` | *Arabidopsis thaliana* | 6,005 | 60,050 | **66,055** | 1:10 | Medium: 1 protein unseen in training |
| `c3_test.tsv` | *Arabidopsis thaliana* | 3,009 | 30,090 | **33,099** | 1:10 | High: both proteins unseen in training |
| `rice_test.tsv` | *Oryza sativa* | 611 | 6,110 | **6,721** | 1:10 | Cross-species transfer test |

### 2. ESMAraPPI (`data/esmarappi/`)
*Reference: Zhou et al., Plant Methods 2023 (`docs/papers/ESMAraPPI.pdf`)*

| Split File | Species | Positives | Negatives | Total Pairs | Ratio | Evaluation Setting |
| :--- | :--- | ---: | ---: | ---: | :---: | :--- |
| `c1_train.tsv` | *Arabidopsis thaliana* | 3,519 | 35,190 | **38,709** | 1:10 | Training partition (C1) |
| `c2_test.tsv` | *Arabidopsis thaliana* | 3,404 | 34,040 | **37,444** | 1:10 | Medium: 1 protein unseen in training |
| `c3_test.tsv` | *Arabidopsis thaliana* | 806 | 8,060 | **8,866** | 1:10 | High: both proteins unseen in training |

---

## Sequence Databases (`data/sequences/`)

The pair TSVs store UniProt IDs. Full proteome FASTAs and compiled `.pkl` dictionaries are gitignored (`data/sequences/*.pkl`), while the rescue files for legacy/secondary UniProt accessions are tracked under `data/sequences/rescue/`:
- `arabidopsis_uniparc_348.fasta` + `arabidopsis_uniparc_mapping.json` (348 legacy TrEMBL IDs in DeepAraPPI)
- `esmarappi_missing.fasta` (7 historical `sec_acc` accessions in ESMAraPPI)
- `rice_missing.fasta` + `rice_missing_ids.txt` + `rice_uniparc_mapping.json` (163 rice cultivar/subspecies IDs)

Build and verify 100% coverage with:
```bash
python scripts/setup_sequences.py build-arabidopsis \
    --input /path/to/uniprot_arabidopsis.fasta \
    --output data/sequences/uniprot_arabidopsis_final.pkl

python scripts/setup_sequences.py build-rice \
    --input /path/to/uniprot_rice.fasta \
    --output data/sequences/uniprot_rice_final.pkl

python scripts/setup_sequences.py verify \
    --seq_db data/sequences/uniprot_arabidopsis_final.pkl \
    --datasets data/deeparappi/c1_train.tsv data/deeparappi/c2_test.tsv data/deeparappi/c3_test.tsv \
               data/esmarappi/c1_train.tsv data/esmarappi/c2_test.tsv data/esmarappi/c3_test.tsv
```
