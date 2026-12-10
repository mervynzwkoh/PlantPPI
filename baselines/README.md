# Published Plant PPI Baselines

Reimplementations of published plant PPI baselines retargeted for **DeepAraPPI** (`data/deeparappi/`) and **ESMAraPPI** (`data/esmarappi/`):

1. **ESMAraPPI** (`train_esmarappi.py`, Zhou et al., *Plant Methods* 2023): Frozen ESM-1b (1280-d) Hadamard product + 5-layer MLP.
2. **ARACoFusion** (`train_aracofusion.py`, Sarkar & Sarkar, *bioRxiv* 2026): ESM-1b + reciprocal sub-vector cross-attention + focal loss with label smoothing + MC-Dropout variance regularization + temperature scaling.
3. **DeepAraPPI** (`train_deeparappi.py`, Zheng et al., *The Plant Journal* 2023): 5-fold CV ensemble of Siamese RCNN (32-d word2vec AA embeddings), Domain2vec MLP, GO2vec MLP, and L2 Logistic Regression meta-classifier.

---

## 1. Prepare Shared Features

### ESM-1b Embeddings (for ESMAraPPI & ARACoFusion)
```bash
# Arabidopsis (all DeepAraPPI + ESMAraPPI splits)
python baselines/extract_esm1b_embeddings.py \
    --seq_db data/sequences/uniprot_arabidopsis_final.pkl \
    --output features/baselines/esm1b_t33_650M_UR50S_ara.pkl \
    --gpu_id 0 --resume

# Rice cross-species test split (optional, for DeepAraPPI Rice eval)
python baselines/extract_esm1b_embeddings.py \
    --datasets data/deeparappi/rice_test.tsv \
    --seq_db data/sequences/uniprot_rice_final.pkl \
    --output features/baselines/esm1b_t33_650M_UR50S_rice.pkl \
    --gpu_id 0 --resume
```

### DeepAraPPI Assets (word2vec + Domain2vec + GO2vec)
Clone `https://github.com/zjy1125/DeepAraPPI.git` into `external/DeepAraPPI` (done automatically by `hpc/setup_hpc_cache.sh`), then run:
```bash
python baselines/prepare_deeparappi_assets.py \
    --repo_dir external/DeepAraPPI \
    --seq_db data/sequences/uniprot_arabidopsis_final.pkl \
    --datasets data/deeparappi/c1_train.tsv data/deeparappi/c2_test.tsv \
               data/deeparappi/c3_test.tsv data/deeparappi/rice_test.tsv \
    --rice_seq_db data/sequences/uniprot_rice_final.pkl \
    --output features/baselines/deeparappi_assets.pkl
```

---

## 2. Train & Evaluate on DeepAraPPI
```bash
python baselines/train_esmarappi.py --suite DeepAraPPI --rice_embeddings features/baselines/esm1b_t33_650M_UR50S_rice.pkl
python baselines/train_aracofusion.py --suite DeepAraPPI --rice_embeddings features/baselines/esm1b_t33_650M_UR50S_rice.pkl
python baselines/train_deeparappi.py --suite DeepAraPPI
```

## 3. Train & Evaluate on ESMAraPPI
```bash
python baselines/train_esmarappi.py --suite ESMAraPPI
python baselines/train_aracofusion.py --suite ESMAraPPI
python baselines/train_deeparappi.py --suite ESMAraPPI
```
