# PPLM Training & Inference Pipeline

Existing PPLM-PPI head retraining and inference work migrated from `AraPPLM`, retargeted to **DeepAraPPI** (`data/deeparappi/`) and **ESMAraPPI** (`data/esmarappi/`), using the `external/PPLM/` submodule.

## Prerequisites
Download the frozen PPLM backbone weights (~650 MB) once:
```bash
cd external/PPLM/weights && bash download_weights.sh && cd ../../..
```

## 4-Stage Pipeline (DeepAraPPI Example)
```bash
# 1. Extract pre-pooled PPLM features for C1, C2, C3, Rice
python pplm_training/extract_features.py \
    --input data/deeparappi/c1_train.tsv \
    --output_dir features/pplm/DeepAraPPI_C1 \
    --seq_db data/sequences/uniprot_arabidopsis_final.pkl --resume

# 2. Train 10-fold CV PPI head across mean, max, min pooling
python pplm_training/train_ppi_head.py \
    --feat_dir features/pplm/DeepAraPPI_C1 \
    --output_dir runs/pplm/deeparappi \
    --pair_list data/deeparappi/c1_train.tsv \
    --dataset_prefix deeparappi_c1 \
    --mode mean --all_folds --seed_round 1

# 3. Select top-5 checkpoints per mode and package ensemble
python pplm_training/select_top_models.py \
    --model_dir runs/pplm/deeparappi \
    --output runs/pplm/deeparappi/ppi_plant_models.pkl \
    --top_k 5 --modes mean max min --seed_round 1

# 4. Evaluate ensemble on C2 / C3 / Rice
python pplm_training/test_ppi_head.py \
    --input data/deeparappi/c2_test.tsv \
    --feat_dir features/pplm/DeepAraPPI_C2 \
    --model_weights runs/pplm/deeparappi/ppi_plant_models.pkl \
    --modes mean max min \
    --output runs/pplm/deeparappi/deepara_c2_combine_mean_max_min_scores.csv
```

See `hpc/run_pplm_deeparappi.pbs` and `hpc/run_pplm_esmarappi.pbs` for complete end-to-end NSCC PBS scripts.
