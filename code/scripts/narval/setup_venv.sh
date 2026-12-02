#!/bin/bash
# One-off, on the LOGIN node (needs internet for nnsight): bash scripts/narval/setup_venv.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
module load gcc arrow/23.0.1 python/3.11 opencv/4.14.0   # opencv module provides cv2 (vllm dep; the wheel is a dummy)
VENV="${RG5_VENV:-$HOME/envs/rg5}"
[[ -d "$VENV" ]] || virtualenv --no-download "$VENV"
source "$VENV/bin/activate"
pip install --no-index --upgrade pip
# Alliance wheelhouse first (built for the cluster's CUDA); pyarrow comes from the arrow module.
pip install --no-index torch transformers accelerate safetensors sentencepiece pandas \
    huggingface_hub pytest
pip install --no-index datasets --no-deps || true
# nnsight may not be in the wheelhouse: fetch it from PyPI on the login node, with the
# wheelhouse versions pinned as constraints so pip never swaps in PyPI torch/CUDA wheels.
if ! pip install --no-index nnsight; then
    # Pull nnsight's deps from the wheelhouse first so pip never builds e.g. pydantic-core
    # from an sdist (needs Rust) off PyPI.
    pip install --no-index pydantic pydantic_core "python-socketio[client]" diffusers ipython \
        einops msgspec toml torchvision
    pip freeze | grep -v '^-e' > /tmp/rg5-constraints.txt
    pip install nnsight -c /tmp/rg5-constraints.txt
fi
# vLLM from the wheelhouse (pins its own torch; currently resolves to 0.25.0 + torch 2.11).
pip install --no-index vllm
pip install -e . --no-deps
python -c "import torch, transformers, nnsight, vllm; print(torch.__version__, transformers.__version__, nnsight.__version__, vllm.__version__)"
