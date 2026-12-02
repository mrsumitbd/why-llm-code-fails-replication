# Source on Narval (login or compute node): `source scripts/narval/env.sh`
# Module order matters: arrow must be loaded before the venv is created or activated.
module load gcc arrow/23.0.1 python/3.11 opencv/4.14.0 apptainer/1.4.5   # opencv: cv2 for vllm

export RG5_ROOT="${RG5_ROOT:-$HOME/mechanistic-interpretability}"
export RG5_VENV="${RG5_VENV:-$HOME/envs/rg5}"
export RG5_WORK="${RG5_WORK:-$SCRATCH/rg5}"          # repo envs, generations, activations
export HF_HOME="${HF_HOME:-$SCRATCH/.cache/huggingface}"
export RG5_MODELS_LOCK="$RG5_ROOT/models.lock.json"
export TOKENIZERS_PARALLELISM=false
# FlashInfer's sampler JIT-compiles with nvcc, which compute jobs lack; greedy decoding
# does not need it, so use the PyTorch sampler.
export VLLM_USE_FLASHINFER_SAMPLER=0

# Compute nodes have no internet; fail fast instead of hanging on the Hub.
if [[ -n "${SLURM_JOB_ID:-}" ]]; then
    export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
fi

[[ -f "$RG5_VENV/bin/activate" ]] && source "$RG5_VENV/bin/activate"
mkdir -p "$RG5_WORK"
# On MIG slices (a100_4g.20gb) vLLM's EngineCore fork hits "Cannot re-initialize CUDA in
# forked subprocess"; spawn works on full GPUs and slices alike.
export VLLM_WORKER_MULTIPROC_METHOD=spawn
# uv used inside the per-repo Apptainer images (rg5.data.envs); pip-installed under scratch.
export RG5_UV="${RG5_UV:-$SCRATCH/rg5-smoke/uvtool/bin/uv}"
# pip's HTTP cache defaults to ~/.cache/pip and filled /home (50 GB) during fetch.
export PIP_CACHE_DIR="${PIP_CACHE_DIR:-$SCRATCH/.cache/pip}"
