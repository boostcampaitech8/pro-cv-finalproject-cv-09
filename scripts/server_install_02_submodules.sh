#!/bin/bash
# Server Install Part 2: SC4D Submodules & Requirements
# Usage: bash scripts/server_install_02_submodules.sh

set -e

# --- Configuration ---
ENV_NAME="final_project"
ENV_PATH="/data/ephemeral/home/envs/$ENV_NAME"
PROJECT_ROOT="/data/ephemeral/home/pro-cv-finalproject-cv-09"
SC4D_ROOT="$PROJECT_ROOT/external/SC4D"

echo "=========================================="
echo "[Part 2] Submodules & Dependencies"
echo "=========================================="

# 0. Activate Env
source /opt/conda/etc/profile.d/conda.sh
conda activate "$ENV_PATH"

# Setup CUDA_HOME again for this session
export CUDA_HOME="$CONDA_PREFIX"
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib:$LD_LIBRARY_PATH"

cd "$SC4D_ROOT"

# 1. Basic Pip Deps
echo "[1/3] Installing requirements.txt..."
pip install -r requirements.txt
pip install onnxruntime-gpu "numpy<2" chamferdist ninja --no-build-isolation

# 2. Submodules
echo "[2/3] Building Submodules..."

# kiui
if [ ! -d "kiuikit" ]; then git clone https://github.com/ashawkey/kiuikit.git; fi
sed -i '1s/^/from typing import Optional\n/' kiuikit/kiui/config.py
sed -i 's/str | None/Optional[str]/' kiuikit/kiui/config.py
pip install ./kiuikit --no-build-isolation

# diff-gaussian-rasterization
if [ ! -d "diff-gaussian-rasterization" ]; then git clone https://github.com/ashawkey/diff-gaussian-rasterization; fi
cd diff-gaussian-rasterization
git submodule update --init --recursive
cd ..
pip install ./diff-gaussian-rasterization --no-build-isolation

# simple-knn
if [ ! -d "simple-knn" ]; then git clone https://github.com/camenduru/simple-knn.git; fi
pip install ./simple-knn --no-build-isolation

# KNN_CUDA
if [ ! -d "KNN_CUDA" ]; then git clone https://github.com/unlimblue/KNN_CUDA.git; fi
if [ ! -d "$CONDA_PREFIX/lib64" ]; then ln -s "$CONDA_PREFIX/lib" "$CONDA_PREFIX/lib64"; fi
pip install ./KNN_CUDA --no-build-isolation

echo "------------------------------------------"
echo "✅ Part 2 Completed Successfully."
echo "Now run: bash scripts/server_install_03_pytorch3d.sh"
echo "------------------------------------------"
