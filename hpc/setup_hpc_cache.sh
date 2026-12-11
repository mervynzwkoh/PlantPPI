#!/bin/bash
# ==============================================================================
# NSCC Login-Node Setup & Weight Cache Helper for PlantPPI
# Run on login node (internet access) before submitting compute PBS jobs:
#   bash hpc/setup_hpc_cache.sh
# ==============================================================================
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$PROJECT_ROOT"

echo "=== [1/4] Preparing External Baselines in external/ ==="
mkdir -p external
if [ ! -d "external/DeepAraPPI/.git" ]; then
    echo "Cloning https://github.com/zjy1125/DeepAraPPI.git ..."
    git clone https://github.com/zjy1125/DeepAraPPI.git external/DeepAraPPI
else
    echo "external/DeepAraPPI already present."
fi

echo -e "\n=== [2/4] Activating Conda Environment (plant_ppi) ==="
if [ -f "$HOME/miniconda3/etc/profile.d/conda.sh" ]; then
    source "$HOME/miniconda3/etc/profile.d/conda.sh"
elif [ -f "$HOME/miniforge3/etc/profile.d/conda.sh" ]; then
    source "$HOME/miniforge3/etc/profile.d/conda.sh"
fi
conda activate plant_ppi

echo -e "\n=== [3/5] Pre-caching ESM-1b Weights on Login Node ==="
python - << 'EOF'
import esm
print("Verifying ESM-1b checkpoint in torch hub cache...")
model, alphabet = esm.pretrained.esm1b_t33_650M_UR50S()
del model
print("ESM-1b weights cached and verified!")
EOF

echo -e "\n=== [4/5] Pre-caching HuggingFace PLM Weights (ESM-2 650M & ProstT5) ==="
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
mkdir -p "$HF_HOME"
python - << 'EOF'
import os
from transformers import AutoModel, AutoTokenizer, T5EncoderModel, T5Tokenizer

cache_dir = os.environ.get("HF_HOME")
print(f"Using HF_HOME={cache_dir}")

print("Caching facebook/esm2_t33_650M_UR50D ...")
AutoTokenizer.from_pretrained("facebook/esm2_t33_650M_UR50D", cache_dir=cache_dir)
m = AutoModel.from_pretrained("facebook/esm2_t33_650M_UR50D", cache_dir=cache_dir)
del m
print("ESM-2 650M cached and verified!")

print("Caching Rostlab/ProstT5 ...")
T5Tokenizer.from_pretrained("Rostlab/ProstT5", do_lower_case=False, cache_dir=cache_dir)
m = T5EncoderModel.from_pretrained("Rostlab/ProstT5", cache_dir=cache_dir)
del m
print("ProstT5 cached and verified!")

try:
    from esm.models.esmc import ESMC
    print("Caching optional EvolutionaryScale ESM-C 600M ...")
    m = ESMC.from_pretrained("esmc_600m")
    del m
    print("ESM-C 600M cached and verified!")
except ImportError:
    print("Optional `esm` SDK (ESM-C) not installed; skipping esmc_600m cache.")
EOF

echo -e "\n=== [5/5] Optional PPLM Weights Check ==="
if [ ! -f "external/PPLM/weights/pplm_t33_650M.pt" ] && [ -f "external/PPLM/weights/download_weights.sh" ]; then
    echo "Downloading PPLM weights into external/PPLM/weights/ ..."
    (cd external/PPLM/weights && bash download_weights.sh)
else
    echo "PPLM weights already present or download script skipped."
fi

echo "HPC cache setup complete!"
