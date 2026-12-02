#!/bin/bash
# One-off, on the Virya SUBMIT node: bash scripts/virya/setup_env.sh
# Versions match the Narval venv (vllm 0.25.0 / torch 2.11 / transformers 5.22.1) so that
# greedy generations are comparable across clusters. vllm pulls its own CUDA torch wheel.
set -euo pipefail
cd "$(dirname "$0")/../.."
ENV="${RG5_CONDA_ENV:-rg5}"
if [[ ! -x "$HOME/miniconda3/bin/conda" ]]; then
    wget -q https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O ~/miniconda.sh
    bash ~/miniconda.sh -b -p ~/miniconda3
fi
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main >/dev/null 2>&1 || true
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r >/dev/null 2>&1 || true
conda env list | grep -q "^$ENV " || conda create -y -n "$ENV" python=3.11
conda activate "$ENV"
pip install --upgrade pip
pip install "vllm==0.25.0" "transformers==5.22.1" accelerate safetensors sentencepiece \
    huggingface_hub pandas pyarrow pytest
pip install -e . --no-deps
python -c "import torch, transformers, vllm; print(torch.__version__, torch.version.cuda, transformers.__version__, vllm.__version__)"
