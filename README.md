# PlantPPI: Plant Protein-Protein Interaction Architecture Research

A clean, experiment-focused repository for designing, trialing, and benchmarking **new model architectures** for plant protein-protein interaction (PPI) prediction on the **DeepAraPPI** and **ESMAraPPI** benchmarks.

> **Project Context & Agent Guide:** See [`docs/PROJECT_CONTEXT.md`](docs/PROJECT_CONTEXT.md) for research objectives, dataset specifications, reference models, benchmark tables, and cross-species transfer analysis, and [`AGENTS.md`](AGENTS.md) for coding-agent guardrails.

---

## Repository Structure

```text
PlantPPI/
├── AGENTS.md            # Coding-agent rules & pointer to docs/PROJECT_CONTEXT.md
├── data/                # Canonical DeepAraPPI & ESMAraPPI TSV splits + sequence rescue files
├── models/              # New PPI architectures (BasePPIModel + MODEL_REGISTRY)
├── configs/             # YAML dataset & model configs for rapid experimentation
├── utils/               # Shared dataset loaders, unified metrics, and run logging
├── scripts/             # Top-level entrypoints: setup_sequences.py, train.py, evaluate.py
├── baselines/           # Published baseline reimplementations (DeepAraPPI, ESMAraPPI, ARACoFusion)
├── pplm_training/       # Existing PPLM training & inference pipeline (scripts only)
├── hpc/                 # NSCC ASPIRE 2A (A100 40GB) PBS job templates
├── external/PPLM/       # PPLM git submodule
├── docs/
│   ├── PROJECT_CONTEXT.md  # Full scientific, benchmark, and engineering context
│   └── papers/             # Reference model PDFs (DeepAraPPI, ESMAraPPI, ARACoFusion)
├── features/            # Cached embeddings/features (gitignored)
├── runs/                # Experiment outputs: runs/<exp_name>/ (gitignored)
└── tests/               # Dataset, metric, and model smoke tests
```

---

## Quick Start

### 1. Environment Setup
```bash
git clone --recurse-submodules <your-repo-url>
cd PlantPPI

conda env create -f environment.yml
conda activate plant_ppi
pip install -e ".[dev,esm]" --no-deps
```

### 2. Sequence Database Setup
DeepAraPPI and ESMAraPPI TSVs contain UniProt ID pairs and binary labels. Build the local sequence lookup `.pkl` files with 100% ID coverage using `scripts/setup_sequences.py` (see [`data/README.md`](data/README.md)):
```bash
# Build Arabidopsis sequence DB from UniProt FASTA (or stream TSV.gz) + rescue FASTAs
python scripts/setup_sequences.py build-arabidopsis \
    --input /path/to/uniprot_arabidopsis.fasta \
    --output data/sequences/uniprot_arabidopsis_final.pkl

# Build Rice sequence DB for DeepAraPPI cross-species evaluation
python scripts/setup_sequences.py build-rice \
    --input /path/to/uniprot_rice.fasta \
    --output data/sequences/uniprot_rice_final.pkl
```

### 3. Trialing a New Model Architecture (3 Steps)
1. **Define & register your model** in `models/my_arch.py` (inheriting `BasePPIModel` and decorating with `@register_model("my_arch")`; see `models/example_mlp.py`), and import it in `models/__init__.py`.
2. **Add a config** in `configs/models/my_arch.yaml`.
3. **Train & evaluate** on DeepAraPPI or ESMAraPPI:
   ```bash
   python scripts/train.py \
       --dataset configs/datasets/deeparappi.yaml \
       --model configs/models/example_mlp.yaml \
       --embeddings features/baselines/esm1b_t33_650M_UR50S_ara.pkl \
       --exp_name example_mlp_deeparappi
   ```
   All configs, checkpoints, per-split prediction CSVs, `metrics.json`, and `benchmark_summary.csv` are saved cleanly to `runs/<exp_name>/`.

### 4. Running Baselines & PPLM
- **Baselines (`DeepAraPPI`, `ESMAraPPI`, `ARACoFusion`)**: see [`baselines/README.md`](baselines/README.md)
- **PPLM PPI Head Retraining**: see [`pplm_training/README.md`](pplm_training/README.md)
- **NSCC HPC Jobs**: see `hpc/*.pbs`

### 5. Running Tests
```bash
pytest -v
```
