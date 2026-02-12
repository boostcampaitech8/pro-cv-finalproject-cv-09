#!/bin/bash
# Server Install Part 3: PyTorch3D (Binary Only)
# Usage: bash scripts/server_install_03_pytorch3d.sh

set -e

# --- Configuration ---
ENV_NAME="final_project"
ENV_PATH="/data/ephemeral/home/envs/$ENV_NAME"
PROJECT_ROOT="/data/ephemeral/home/pro-cv-finalproject-cv-09"
SC4D_ROOT="$PROJECT_ROOT/external/SC4D"

echo "=========================================="
echo "[Part 3] PyTorch3D Installation"
echo "=========================================="

# 0. Activate Env
source /opt/conda/etc/profile.d/conda.sh
conda activate "$ENV_PATH"

# 1. PyTorch3D
echo "Installing PyTorch3D (Binary Only)..."
# Force binary install to prevent compilation crash
pip install pytorch3d --only-binary=pytorch3d -f https://dl.fbaipublicfiles.com/pytorch3d/packaging/wheels/py39_cu118_pyt201/download.html

# 2. Final Verification
echo "Verifying SC4D..."
cd "$SC4D_ROOT"
python main_sc4d.py --help > /dev/null

if [ $? -eq 0 ]; then
    echo "------------------------------------------"
    echo "🎉 ALL SYSTEMS GO! SC4D Installed."
    echo "------------------------------------------"
else
    echo "❌ Verification Failed. Please check logs."
    exit 1
fi
