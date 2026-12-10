# Coding Agent Instructions (`PlantPPI`)

Read [`docs/PROJECT_CONTEXT.md`](docs/PROJECT_CONTEXT.md) before designing, modifying, or benchmarking any model in this repository. It contains the full research objectives, dataset specifications, reference model summaries, published & PPLM benchmark scoreboards, and cross-species transfer failure analysis.

## Repository Layout
- `data/deeparappi/`, `data/esmarappi/` — canonical TSV splits (`protein_a\tprotein_b\tlabel`, 1:10 pos:neg)
- `data/sequences/` — sequence DB setup (`scripts/setup_sequences.py`) and `rescue/` FASTAs
- `models/` — new architectures (`BasePPIModel` in `models/base.py` + `@register_model`)
- `configs/` — YAML dataset and model configs
- `utils/` — shared data loaders (`data.py`), metrics (`metrics.py`), run logging (`runs.py`)
- `scripts/` — `setup_sequences.py`, `train.py`, `evaluate.py`
- `baselines/` — DeepAraPPI, ESMAraPPI, and ARACoFusion reference implementations
- `pplm_training/` — PPLM feature extraction, 10-fold head training, and evaluation scripts
- `hpc/` — NSCC ASPIRE 2A (A100 40GB) PBS job templates and login-node cache script
- `tests/` — dataset integrity, metrics, and CPU smoke tests

## Mandatory Guardrails
1. **Strict Split Hygiene:** Train, validate, tune hyperparameters, and early-stop **only** on `c1_train.tsv`. Never leak `c2_test.tsv`, `c3_test.tsv`, or `rice_test.tsv`.
2. **Evaluation Standard:** Use **AUPRC** as primary metric alongside AUROC, F1, MCC, Precision, Recall, Specificity, and Top-K via `utils/metrics.py` / `scripts/evaluate.py`.
3. **Fair Modality Usage:** Any input modality (sequences, PLM embeddings, predicted structures, GO/domain/localization annotations) is allowed, provided Rice evaluation has zero leakage and any annotation coverage gaps are reported transparently.
4. **Clean Experimentation:** Register new models in `models/`, add a YAML config in `configs/models/`, and write all outputs under gitignored `runs/<exp_name>/`.
5. **NSCC Offline Compute:** Compute nodes (single A100 40GB) lack outbound internet access; ensure weights/assets are cacheable offline via `hpc/setup_hpc_cache.sh`.
6. **Verify Changes:** Run `pytest -v` after modifying models, utilities, or scripts.
