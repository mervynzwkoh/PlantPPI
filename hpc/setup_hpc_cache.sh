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

echo -e "\n=== [3/4] Pre-caching ESM-1b Weights on Login Node ==="
python - << 'EOF'
import esm
print("Verifying ESM-1b checkpoint in torch hub cache...")
model, alphabet = esm.pretrained.esm1b_t33_650M_UR50S()
del model
print("ESM-1b weights cached and verified!")
EOF

echo -e "\n=== [4/4] Optional PPLM Weights Check ==="
if [ ! -f "external/PPLM/weights/pplm_t33_650M.pt" ] && [ -f "external/PPLM/weights/download_weights.sh" ]; then
    echo "Downloading PPLM weights into external/PPLM/weights/ ..."
    (cd external/PPLM/weights && bash download_weights.sh)
else
    echo "PPLM weights already present or download script skipped."
fi

echo "HPC cache setup complete!"
