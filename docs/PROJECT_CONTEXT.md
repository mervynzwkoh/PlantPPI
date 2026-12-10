# PlantPPI Project Context for Coding Agents

> **Purpose:** Authoritative technical, scientific, and benchmarking context for coding agents developing, training, and evaluating new plant protein–protein interaction (PPI) prediction architectures in `PlantPPI`.

---

## 1. Research Objectives & Current Scope

### Project Objectives
1. **Benchmark Dataset Construction:** Construct a benchmark dataset for plant protein–protein interaction prediction by collecting experimentally validated plant PPIs (e.g., *Arabidopsis*) from public databases and literature, together with a corresponding negative dataset for model evaluation.
2. **PLM Evaluation & Cross-Species Generalization:** Evaluate protein language model–based approaches for plant PPI prediction by benchmarking existing models on the curated dataset and analyzing their generalization performance across different plant species.
3. **Plant-Specific Model Development:** Develop and evaluate a plant-specific PPI prediction model by adapting or fine-tuning protein language model representations for plant proteins, and compare its performance with existing sequence-based prediction methods.
4. **Reproducible Pipeline:** Provide a reproducible prediction pipeline for plant PPI prediction, including dataset preparation, model inference, benchmarking, and documentation for future research use.

### Current Focus & Scope
- **Active Focus (Objectives 2–4):** Because issues were identified in the custom `AraPPLM` dataset from Objective 1, this repository focuses on **Objectives 2–4** using the established **DeepAraPPI** and **ESMAraPPI** benchmark datasets.
- **Architectural Exploration:** The immediate research goal is to **develop and systematically benchmark different model architectures** to identify which architectures perform best on plant PPI data—both within *Arabidopsis thaliana* (unseen proteins) and under cross-species transfer (e.g., *Oryza sativa* / rice). New architectures do **not** need to involve PPLM.
- **Permitted Input Modalities:** Any input modality is permitted (raw amino acid sequences, pretrained PLM embeddings, predicted 3D structures/contacts, or biological annotations such as GO terms, protein domains, or subcellular localization), provided **cross-species evaluation on Rice remains strictly fair** (zero Rice training/tuning leakage, and transparent reporting of corpus coverage / out-of-vocabulary handling when using auxiliary annotations).

---

## 2. Benchmark Datasets

All dataset splits are stored as canonical 3-column, UNIX-LF tab-separated files (`protein_a\tprotein_b\tlabel`) with binary labels (`1` = interacting, `0` = non-interacting) and a **1:10 positive-to-negative class ratio**. Partitions follow the **Park & Marcotte (2012)** pair-input evaluation scheme:
- **C1 (`c1_train.tsv`):** Training partition.
- **C2 (`c2_test.tsv`):** Medium difficulty — exactly **one** protein in each test pair appears in C1, and the other is unseen.
- **C3 (`c3_test.tsv`):** High difficulty — **both** proteins in each test pair are unseen in C1.
- **Rice (`rice_test.tsv`):** Cross-species generalization test set (*Oryza sativa*).

### 2.1 DeepAraPPI (`data/deeparappi/`, Zheng et al. 2023)
- **Positive Data:** Collected from BioGRID, DIP, IntAct, MINT, and TAIR and filtered via the HIPPIE scoring scheme to high-confidence interactions (`score >= 0.72`), yielding 11,858 *Arabidopsis* PPIs (from 49,398 raw interactions across 10,330 proteins). Rice positives (611 PPIs across 555 proteins) were curated from DIP, MINT, BioGRID, IntAct, and Wierbowski et al. (2020) after removing self, non-physical, and redundant interactions.
- **Negative Data:** Randomly sampled from the UniProt *Arabidopsis* reference proteome (28,361 sequences after removing proteins `< 40 aa` or containing non-standard amino acids), constrained so paired proteins neither belong to known interactions nor share the same subcellular localization (1:10 ratio).

| Split File | Species | Positives | Negatives | Total Pairs | Ratio | Evaluation Role |
| :--- | :--- | ---: | ---: | ---: | :---: | :--- |
| `data/deeparappi/c1_train.tsv` | *A. thaliana* | 2,844 | 28,440 | **31,284** | 1:10 | Training partition (C1) |
| `data/deeparappi/c2_test.tsv` | *A. thaliana* | 6,005 | 60,050 | **66,055** | 1:10 | Test: 1 protein unseen |
| `data/deeparappi/c3_test.tsv` | *A. thaliana* | 3,009 | 30,090 | **33,099** | 1:10 | Test: both proteins unseen |
| `data/deeparappi/rice_test.tsv` | *O. sativa* | 611 | 6,110 | **6,721** | 1:10 | Cross-species transfer test |

### 2.2 ESMAraPPI (`data/esmarappi/`, Zhou et al. 2023)
- **Positive Data:** Curated from IntAct (*direct interaction* and *physical association* types) filtered to `MIscore >= 0.45`, yielding 7,729 *Arabidopsis* PPIs.
- **Negative Data:** Positive proteins were removed from the *Arabidopsis* protein pool, remaining candidates sharing `>= 40%` sequence identity with positive proteins were filtered out, internal redundancy was reduced at a `40%` sequence identity cutoff (retaining 8,382 proteins), and non-interacting pairs were randomly sampled at a 1:10 ratio (77,290 negatives).

| Split File | Species | Positives | Negatives | Total Pairs | Ratio | Evaluation Role |
| :--- | :--- | ---: | ---: | ---: | :---: | :--- |
| `data/esmarappi/c1_train.tsv` | *A. thaliana* | 3,519 | 35,190 | **38,709** | 1:10 | Training partition (C1) |
| `data/esmarappi/c2_test.tsv` | *A. thaliana* | 3,404 | 34,040 | **37,444** | 1:10 | Test: 1 protein unseen |
| `data/esmarappi/c3_test.tsv` | *A. thaliana* | 806 | 8,060 | **8,866** | 1:10 | Test: both proteins unseen |

### 2.3 Sequence Resolution (`data/sequences/`)
Benchmark TSVs store UniProt accessions only. Full-length amino acid sequences are resolved via pickled lookup dictionaries built by [`scripts/setup_sequences.py`](../scripts/setup_sequences.py):
- `data/sequences/uniprot_arabidopsis_final.pkl` — merges primary UniProt *Arabidopsis* sequences with `data/sequences/rescue/arabidopsis_uniparc_348.fasta` (348 legacy TrEMBL accessions) and `data/sequences/rescue/esmarappi_missing.fasta` (7 historical `sec_acc` accessions) for **100.00% coverage** across all DeepAraPPI and ESMAraPPI *Arabidopsis* splits.
- `data/sequences/uniprot_rice_final.pkl` — merges primary UniProt *Oryza sativa* sequences with `data/sequences/rescue/rice_missing.fasta` (163 cultivar/subspecies UniParc accessions) for **100.00% coverage** on `rice_test.tsv`.

---

## 3. Reference Models

Full PDFs for the plant reference models are stored in `docs/papers/` (`DeepAraPPI.pdf`, `ESMAraPPI.pdf`, `ARACoFusion.pdf`). Reimplementations live in [`baselines/`](../baselines/README.md) and [`pplm_training/`](../pplm_training/README.md).

### 3.1 DeepAraPPI (Zheng et al., *The Plant Journal* 2023)
- **Implementation:** [`baselines/train_deeparappi.py`](../baselines/train_deeparappi.py), [`baselines/prepare_deeparappi_assets.py`](../baselines/prepare_deeparappi_assets.py)
- **Architecture:** 5-fold CV ensemble of three separate predictors combined by an L2-penalized Logistic Regression meta-classifier (tuned via 5-fold `GridSearchCV`):
  1. **RCNN (sequence-only):** 32-d CBOW `word2vec` amino acid embeddings (window=3, padded/truncated to `L = 2000`) → 5 stacked `[Conv1D(50, k=3) → MaxPool1D(3) → BiGRU(50) + residual concat]` blocks → Conv1D(50) → GlobalAvgPool → element-wise product `s1 * s2` → Dense(100→28→2, LeakyReLU 0.3, Softmax).
  2. **Domain2vec (annotation):** 128-d `node2vec` embeddings on a domain interaction graph → concatenated `[s1; s2]` (256-d) → MLP (`256→64→16→2`, LeakyReLU 0.1, Softmax).
  3. **GO2vec (annotation):** 128-d `node2vec` embeddings on a GO term graph → identical concatenated MLP architecture.
- **Known Limitation:** Domain2vec, GO2vec, and the integrated LR model depend on pre-computed annotation graph corpora; out-of-corpus proteins (such as unseen *Arabidopsis* or non-model plant proteins lacking annotations) fall back to zero vectors or cannot be predicted by annotation branches.

### 3.2 ESMAraPPI (Zhou et al., *Plant Methods* 2023)
- **Implementation:** [`baselines/train_esmarappi.py`](../baselines/train_esmarappi.py), [`baselines/extract_esm1b_embeddings.py`](../baselines/extract_esm1b_embeddings.py)
- **Architecture:** Frozen **ESM-1b** (`esm1b_t33_650M_UR50S`, max 1022 residues) final-layer (layer 33) mean-pooled 1280-d embeddings per protein → symmetric Hadamard product `e1 ⊙ e2` (1280-d) → 4-hidden-layer MLP (`1280→1024→512→128→16→1`, ReLU, Sigmoid).
- **Training:** `BCELoss`, `Adam(lr=1e-3)`, `batch_size=128`, 40 epochs (~56s training and ~0.1s C3 inference reported in paper).

### 3.3 ARACoFusion (Sarkar & Sarkar, *bioRxiv* 2026)
- **Implementation:** [`baselines/train_aracofusion.py`](../baselines/train_aracofusion.py)
- **Architecture:** Frozen **ESM-1b** (1280-d) → reciprocal sub-vector multi-head cross-attention (`H=8` heads over reshaped `[B, 8, 160]` tokens, producing `c1`, `c2` ∈ ℝ^1280) + 2-layer GELU latent projector (`1280→1024→512`, `a1`, `a2`) + explicit pairwise features `P_prod = p1 ⊙ p2` and `P_diff = |p1 − p2|` → concatenated `Z = [p1; p2; c1; c2; P_prod; P_diff; a1; a2]` ∈ ℝ^8704 → `BatchNorm1d` + 2-layer GELU/Dropout classifier (`8704→1024→256→1`).
- **Training & Calibration:** `AdamW(lr=6.81383e-4)`, Focal Loss with label smoothing (`gamma=3.892573`, `smoothing=0.0514500`), MC-Dropout variance regularization across `M=3` forward passes (`lambda=0.579057`), and post-hoc temperature scaling (`T=0.58`, reducing ECE from 0.034 to 0.020).

### 3.4 PPLM / PPLM-PPI (Liu, Chen & Zhang, *Nature Communications* 2026)
- **Implementation:** [`external/PPLM/`](../external/PPLM) (submodule) + [`pplm_training/`](../pplm_training/README.md)
- **Backbone:** Paired-sequence 650M-parameter Transformer (33 layers, 20 attention heads) initialized from ESM2-650M and further pretrained via MLM on >3.3M PDB and STRING protein pairs. Uses a hybrid attention mechanism combining RoPE for intra-chain pairs and position-free attention for inter-chain pairs gated by learnable per-layer/per-head weights. Combined sequence pairs are cropped proportionally to `LA + LB <= 1020` residues (`<= 1024` tokens with boundary markers).
- **Downstream PPLM-PPI Head:** Extracts pooled layer-33 representations (`mean`, `max`, `min`) for inter-protein attention (`660-d`), intra-protein attention A/B (`660-d` each), and residue embeddings A/B (`1280-d` each) → linear projections to `660-d` → 5-way concat (`3300-d`) → 5-layer `LayerNorm+ReLU` MLP (`3300→1024→512→256→128→1`, Sigmoid). Trained via 10-fold CV (`AdamW lr=5e-5`, BCE, 15 epochs) with top-5 checkpoints ensembled across pooling modes and symmetric A↔B averaging.

---

## 4. Benchmark Results

All metrics below are gathered from the published reference papers (`DeepAraPPI.pdf`, `ESMAraPPI.pdf`, `ARACoFusion.pdf`, `Lit_Review_*.md`) and our executed PPLM evaluations (`AraPPLM/results/`). Bold indicates highest value per column within each category where directly comparable; `—` denotes not reported in the source.

### 4.1 DeepAraPPI Benchmark (*Arabidopsis* C1/C2/C3 & *Oryza sativa* Rice)

| Model | Source | C1 (Task1) AUPRC | C2 (Task2) AUPRC | C3 (Task3) AUPRC | Rice (Task4) AUPRC | Rice AUROC | Rice F1 | Rice MCC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| RF + AC | DeepAraPPI paper | 0.875 | 0.657 | 0.276 | — | — | — | — |
| RF + CT | DeepAraPPI paper | 0.892 | 0.712 | 0.392 | — | — | — | — |
| RF + DPC | DeepAraPPI paper | 0.903 | 0.720 | 0.434 | 0.171 | — | — | — |
| DeepAraPPI — RCNN (seq-only) | DeepAraPPI paper | 0.925 | 0.746 | 0.481 | 0.248 | — | — | — |
| DeepAraPPI — Domain2vec | DeepAraPPI paper | 0.868 | 0.780 | 0.681 | 0.279 | — | — | — |
| DeepAraPPI — GO2vec | DeepAraPPI paper | 0.939 | 0.871 | 0.803 | 0.265 | — | — | — |
| DeepAraPPI (Integrated LR) | DeepAraPPI paper | **0.965** | **0.897** | **0.825** | 0.305 | — | — | — |
| ESMAraPPI (on Rice) | ARACoFusion paper | — | — | — | 0.2938 | 0.7034 | 0.3285 | 0.2700 |
| ARACoFusion (on Rice) | ARACoFusion paper | — | — | — | 0.3519 | 0.6864 | 0.3438 | 0.2734 |
| **PPLM Zero-Shot** (`mean+max`) | Local eval | 0.6095 | 0.5738 | 0.5525 | **0.4297** | **0.7561** | **0.3982** | **0.3944** |
| **PPLM C1-Trained** (`combine_mean_max`) | Local eval | — | 0.8664 | 0.8034 | 0.3477 | 0.7081 | 0.3237 | 0.2480 |

*Note:* In the DeepAraPPI paper, Task1 used a random 80/20 split of all 11,858 high-quality PPIs rather than C1 alone. Additionally, when DeepAraPPI retrained GO2vec on a **hybrid *Arabidopsis* + Rice** training set (not zero-shot cross-species), Rice AUPRC rose from 0.285 to 0.561 on their held-out Rice subset.

**Full Multi-Metric Breakdown for PPLM on DeepAraPPI:**

| PPLM Variant | Split | AUPRC | AUROC | F1 (0.5) | Precision | Recall | Specificity | MCC | Accuracy |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Zero-Shot** | C1 (31,284) | 0.6095 | 0.8991 | 0.4131 | 0.8571 | 0.2722 | 0.9955 | 0.4595 | 0.9297 |
| **Zero-Shot** | C2 (66,055) | 0.5738 | 0.8828 | 0.3809 | 0.8514 | 0.2453 | 0.9957 | 0.4339 | 0.9275 |
| **Zero-Shot** | C3 (33,099) | 0.5525 | 0.8710 | 0.3724 | 0.8272 | 0.2403 | 0.9950 | 0.4218 | 0.9264 |
| **Zero-Shot** | Rice (6,721) | **0.4297** | **0.7561** | **0.3982** | 0.6367 | 0.2897 | 0.9835 | **0.3944** | 0.9204 |
| **C1-Trained (`combine_mean_max`)** | C2 (66,055) | 0.8664 | 0.9662 | 0.7872 | 0.8865 | 0.7079 | 0.9909 | 0.7743 | 0.9652 |
| **C1-Trained (`combine_mean_max`)** | C3 (33,099) | 0.8034 | 0.9534 | 0.7042 | 0.8504 | 0.6009 | 0.9894 | 0.6922 | 0.9541 |
| **C1-Trained (`combine_mean_max`)** | Rice (6,721) | 0.3477 | 0.7081 | 0.3237 | 0.2794 | 0.3846 | 0.9008 | 0.2480 | 0.8539 |

*Additional published Rice metrics from ARACoFusion paper:* ESMAraPPI (Prec 0.3638, Rec 0.2995, Spec 0.9476, Acc 0.8887); ARACoFusion (Prec 0.3176, Rec 0.3748, Spec 0.9195, Acc 0.8700).

---

### 4.2 ESMAraPPI Benchmark (*Arabidopsis* C2 & C3)

| Model | Source | C2 AUPRC | C2 AUROC | C2 F1 | C2 MCC | C3 AUPRC | C3 AUROC | C3 F1 | C3 MCC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| D-SCRIPT | ESMAraPPI paper | 0.292 | 0.781 | — | — | 0.291 | 0.739 | — | — |
| RAPPPID | ESMAraPPI paper | 0.516 | 0.852 | — | — | 0.371 | 0.800 | — | — |
| PIPR | ESMAraPPI paper | 0.588 | 0.871 | — | — | 0.387 | 0.780 | — | — |
| TAGPPI (AF2 contacts) | ESMAraPPI paper | 0.700 | 0.925 | — | — | 0.554 | 0.873 | — | — |
| AraPPINet | ESMAraPPI paper | — | — | — | 0.551 | — | — | — | 0.534 |
| DeepAraPPI — RCNN | ESMAraPPI paper | 0.541 | 0.852 | — | — | 0.331 | 0.778 | — | — |
| DeepAraPPI — Domain2vec | ESMAraPPI paper | 0.706 | 0.884 | — | — | 0.639 | 0.845 | — | — |
| DeepAraPPI — GO2vec | ESMAraPPI paper | 0.771 | 0.942 | — | — | 0.709 | 0.917 | — | — |
| DeepAraPPI (Integrated) | ESMAraPPI paper | **0.871** | **0.978** | — | — | 0.785 | 0.944 | — | — |
| ESMAraPPI (Zhou et al. 2023) | ESMAraPPI paper | 0.834* | 0.966 | — | 0.708 | **0.810** | **0.960** | — | 0.688 |
| ESMAraPPI (re-eval in ARACoFusion) | ARACoFusion paper | 0.8358 | 0.9665 | 0.6551 | 0.6669 | 0.8085 | 0.9593 | 0.6389 | 0.6534 |
| ARACoFusion (Optuna-tuned) | ARACoFusion paper | 0.8546 | 0.9548 | **0.7982** | **0.7817** | 0.8066 | 0.9308 | **0.7461** | **0.7326** |
| **PPLM Zero-Shot** (`mean+max`) | Local eval | 0.5092 | 0.8563 | 0.3480 | 0.4044 | 0.5610 | 0.8657 | 0.4127 | 0.4537 |
| **PPLM C1-Trained** (`combine_mean_max`) | Local eval | 0.8404** | 0.9628 | 0.7333 | 0.7270 | 0.8092 | 0.9532 | 0.7120 | 0.7099 |

*\*ESMAraPPI paper reports 0.834 in Abstract/Fig. 3–4 and 0.824 in Table 3.*
*\*\*Archived ESMAraPPI C2 feature-eval CSV contained 3,408 positive / 34,036 negative rows (37,444 total), vs. 3,404 / 34,040 in canonical `c2_test.tsv`.*

**Full Multi-Metric Breakdown (ARACoFusion & PPLM on ESMAraPPI):**

| Model | Split | AUPRC | AUROC | F1 | Precision | Recall | Specificity | MCC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| ESMAraPPI (Zhou et al. 2023) | C2 / C3 | 0.834 / 0.810 | 0.966 / 0.960 | — | 0.901 / 0.902 | 0.589 / 0.557 | 0.994 / 0.994 | 0.708 / 0.688 |
| ARACoFusion (Sarkar & Sarkar 2026) | C2 (37,444) | 0.8546 | 0.9548 | 0.7982 | 0.8568 | 0.7471 | 0.9875 | 0.7817 |
| ARACoFusion (Sarkar & Sarkar 2026) | C3 (8,866) | 0.8066 | 0.9308 | 0.7461 | 0.8644 | 0.6563 | 0.9897 | 0.7326 |
| **PPLM Zero-Shot** | C2 (37,444) | 0.5092 | 0.8563 | 0.3480 | 0.8313 | 0.2200 | 0.9955 | 0.4044 |
| **PPLM Zero-Shot** | C3 (8,866) | 0.5610 | 0.8657 | 0.4127 | 0.8340 | 0.2742 | 0.9945 | 0.4537 |
| **PPLM C1-Trained (`combine_mean_max`)** | C2 (37,444) | 0.8404 | 0.9628 | 0.7333 | 0.9023 | 0.6177 | 0.9933 | 0.7270 |
| **PPLM C1-Trained (`combine_mean_max`)** | C3 (8,866) | 0.8092 | 0.9532 | 0.7120 | 0.9110 | 0.5844 | 0.9943 | 0.7099 |

*Reference (non-plant PPLM-PPI cross-species performance from Liu et al. 2026, trained on H. sapiens):* Mean AUPRC `0.848 ± 0.078` across *M. musculus* (0.920), *D. melanogaster* (0.906), *C. elegans* (0.883), *S. cerevisiae* (0.745), and *E. coli* (0.784).

---

### 4.3 PPLM 6-Way Pooling Ablation (C1-Trained Head)

Comparing all 6 pooling combinations (`mean`, `max`, `min`, `combine_mean_max`, `combine_mean_max_min`, `combine_mean_min`) from the archived C1-retrained PPLM runs highlights the divergence between *Arabidopsis* performance and Rice cross-species transfer:

| Pooling Mode | DeepAraPPI C2 AUPRC / AUROC | DeepAraPPI C3 AUPRC / AUROC | DeepAraPPI Rice AUPRC / AUROC | ESMAraPPI C2 AUPRC / AUROC | ESMAraPPI C3 AUPRC / AUROC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `mean` | 0.8439 / 0.9620 | 0.7741 / 0.9495 | 0.2673 / 0.6998 | 0.8164 / 0.9595 | 0.7904 / 0.9522 |
| `max` | 0.8504 / 0.9597 | 0.7861 / 0.9450 | **0.3734** / 0.7060 | 0.8240 / 0.9544 | 0.7862 / 0.9402 |
| `min` | 0.8034 / 0.9490 | 0.7377 / 0.9386 | 0.3020 / 0.6978 | 0.7881 / 0.9489 | 0.7585 / 0.9377 |
| `combine_mean_max` | **0.8664** / 0.9662 | 0.8034 / 0.9534 | 0.3477 / 0.7081 | **0.8404** / **0.9628** | **0.8092** / **0.9532** |
| `combine_mean_max_min` | 0.8646 / **0.9664** | **0.8045** / **0.9556** | 0.3329 / **0.7086** | 0.8377 / 0.9627 | 0.8066 / 0.9531 |
| `combine_mean_min` | 0.8497 / 0.9634 | 0.7859 / 0.9532 | 0.3055 / 0.7050 | 0.8210 / 0.9601 | 0.7940 / 0.9510 |

- On *Arabidopsis* C2 and C3, `combine_mean_max` and `combine_mean_max_min` achieve the highest AUPRC (`0.8664`/`0.8045` on DeepAraPPI; `0.8404`/`0.8092` on ESMAraPPI).
- On Rice cross-species transfer, `max`-only (`0.3734`) outperforms `combine_mean_max` (`0.3477`) and `mean`-only (`0.2673`), yet **every** C1-retrained PPLM configuration scores lower on Rice than **zero-shot PPLM (`0.4297`)**.

---

## 5. Key Challenge: Cross-Species Generalization Failure (*Arabidopsis* → *Oryza sativa*)

A central empirical finding across all tested baselines and PPLM experiments is that **models perform well on *Arabidopsis* yet fail to transfer reliably to other plant species such as Rice**:

1. **Consistent Sharp Drop on Rice:** Supervised models trained on *Arabidopsis* C1 achieve `0.80–0.90` AUPRC on *Arabidopsis* C2/C3, but fall to `0.25–0.35` AUPRC on Rice (`DeepAraPPI` 0.305, `ESMAraPPI` 0.2938, `ARACoFusion` 0.3519, `PPLM C1-Trained` 0.3477).
2. **Negative Transfer from *Arabidopsis* Head Retraining:** Comparing `PPLM Zero-Shot` vs. `PPLM C1-Trained` (`combine_mean_max`) on DeepAraPPI:
   - *Arabidopsis* C2 AUPRC: `0.5738 → 0.8664` (`+0.2926`)
   - *Arabidopsis* C3 AUPRC: `0.5525 → 0.8034` (`+0.2509`)
   - *Oryza sativa* Rice AUPRC: `0.4297 → 0.3477` (`-0.0820`, and `-0.1624` for `mean`-only pooling)
   Retraining the MLP classification head on *Arabidopsis* C1 over-specializes the decision boundary to *Arabidopsis* interaction/negative-sampling distributions and erases general cross-species PPI signals present in the zero-shot weights.
3. **Biological & Dataset Factors Reported in Literature:**
   - **Dicot–Monocot Divergence & Paralog Divergence:** *Arabidopsis* (dicot) and *Oryza sativa* (monocot) diverged ~150 Mya; plant genomes undergo extensive whole-genome and tandem gene duplications, creating paralogs that retain high sequence similarity while rewiring interaction partners.
   - **Negative-Class & Corpus Bias:** Both C1 datasets rely on 1:10 random/subcellular negative pairing, biasing classifiers toward *Arabidopsis* proteome degree/background distributions (noted in `ARACoFusion.pdf` and `DeepAraPPI.pdf`). Meanwhile, GO/domain-graph methods (`GO2vec`, `Domain2vec`) suffer out-of-corpus coverage gaps when applied to less-annotated non-model crops.

---

## 6. Engineering, Evaluation & HPC Rules for Coding Agents

1. **Strict Anti-Leakage Split Discipline:**
   - Train, validate, select checkpoints, tune hyperparameters, and calibrate thresholds **exclusively** using `c1_train.tsv` (via stratified holdout or CV on C1).
   - **Never** train, validate, tune, or select models using `c2_test.tsv`, `c3_test.tsv`, or `rice_test.tsv`.
2. **Evaluation Metrics & Reporting:**
   - **Primary Metric:** **AUPRC** (`average_precision_score`), given the 1:10 class imbalance.
   - Always compute and report the full suite via [`utils/metrics.py`](../utils/metrics.py) / [`scripts/evaluate.py`](../scripts/evaluate.py): `AUPRC`, `AUC_PR_Trapz`, `AUROC`, `F1_Score`, `Precision`, `Sensitivity_Recall`, `Specificity`, `MCC`, `Accuracy`, `Top10`, `Top20`, `Top50`.
3. **Pair Order Invariance:**
   - Physical PPI prediction is symmetric (`(A, B) == (B, A)`). Unless a model architecture is strictly order-invariant by construction (e.g., pure Hadamard `e1 ⊙ e2`), apply random `A ↔ B` swapping during training and symmetric averaging `0.5 * (p(A, B) + p(B, A))` at inference.
4. **Adding & Running New Architectures:**
   - Implement new `BasePPIModel` subclasses in `models/` and register them via `@register_model("<name>")` in `models/__init__.py` (see [`models/example_mlp.py`](../models/example_mlp.py)).
   - Add matching YAML configs in `configs/models/<name>.yaml` and run via [`scripts/train.py`](../scripts/train.py).
   - Store all run artifacts (`config.yaml`, checkpoints, per-split `*_scores.csv`, `metrics.json`, `benchmark_summary.csv`) under gitignored `runs/<exp_name>/`.
   - Keep `tests/` passing (`pytest -v`) after adding or modifying models or utilities.
5. **HPC Execution Constraints (NSCC ASPIRE 2A):**
   - Target GPU node: single **NVIDIA A100 40GB** (`environment.yml` conda env `plant_ppi`, PBS templates in `hpc/`).
   - Compute nodes have **no outbound internet access**: pre-download and cache all HuggingFace/ESM/PPLM weights and external assets on the login node (see [`hpc/setup_hpc_cache.sh`](../hpc/setup_hpc_cache.sh)) before submitting `qsub` jobs.
