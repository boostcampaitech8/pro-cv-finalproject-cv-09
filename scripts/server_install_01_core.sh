#!/bin/bash
# Server Install Part 1: Core Environment & CUDA
# Usage: bash scripts/server_install_01_core.sh

set -e

# --- Configuration ---
ENV_NAME="final_project"
ENV_PATH="/data/ephemeral/home/envs/$ENV_NAME"

echo "=========================================="
echo "[Part 1] Core Environment Setup"
echo "Target: $ENV_PATH"
echo "=========================================="

# 1. Conda Setup
echo "[1/3] Setting up Conda..."
source /opt/conda/etc/profile.d/conda.sh

if [ ! -d "$ENV_PATH" ]; then
    echo "Creating environment..."
    conda create -p "$ENV_PATH" python=3.9 -y
else
    echo "Environment exists. Proceeding..."
fi
conda activate "$ENV_PATH"

# 2. CUDA & PyTorch
echo "[2/3] Installing CUDA 11.8 & PyTorch 2.0.1..."
conda install -c "nvidia/label/cuda-11.8.0" cuda-toolkit -y
pip install torch==2.0.1 torchvision==0.15.2 torchaudio==2.0.2 --index-url https://download.pytorch.org/whl/cu118

# 3. Header Fixes
echo "[3/3] Applying Header Fixes (CCCL/Thrust)..."
conda remove -y --force cuda-cccl cuda-cccl_linux-64 || true
rm -rf "$CONDA_PREFIX/include/cuda" "$CONDA_PREFIX/include/thrust" "$CONDA_PREFIX/include/cub" "$CONDA_PREFIX/include/nv" "$CONDA_PREFIX/include/cccl"

TEMP_DIR=$(mktemp -d)
pushd "$TEMP_DIR" > /dev/null
git clone --recursive --branch 1.17.2 https://github.com/NVIDIA/thrust.git
cp -r thrust/thrust "$CONDA_PREFIX/include/"
git clone --recursive --branch 1.17.2 https://github.com/NVIDIA/cub.git
cp -r cub/cub "$CONDA_PREFIX/include/"
git clone --recursive --branch 1.8.1 https://github.com/NVIDIA/libcudacxx.git
cp -r libcudacxx/include/cuda "$CONDA_PREFIX/include/"
cp -r libcudacxx/include/nv "$CONDA_PREFIX/include/"
popd > /dev/null
rm -rf "$TEMP_DIR"

echo "------------------------------------------"
echo "✅ Part 1 Completed Successfully."
echo "Now run: bash scripts/server_install_02_submodules.sh"
echo "------------------------------------------"
