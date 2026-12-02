# Source on Virya (submit or compute node): `source scripts/virya/env.sh`
# Conda env from scripts/virya/setup_env.sh; $HOME is NFS, shared by all nodes.
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate "${RG5_CONDA_ENV:-rg5}"

export RG5_ROOT="${RG5_ROOT:-$HOME/mechanistic-interpretability}"
export RG5_WORK="${RG5_WORK:-$HOME/rg5}"             # generations (and later activations)
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export RG5_MODELS_LOCK="$RG5_ROOT/models.lock.json"
export TOKENIZERS_PARALLELISM=false
# FlashInfer's sampler JIT-compiles with nvcc; greedy decoding does not need it.
export VLLM_USE_FLASHINFER_SAMPLER=0
# On Virya MIG nodes the EngineCore fork hits "Cannot re-initialize CUDA in forked subprocess".
export VLLM_WORKER_MULTIPROC_METHOD=spawn

# Models are pre-downloaded on the submit node; never hit the Hub from a job.
if [[ -n "${SLURM_JOB_ID:-}" ]]; then
    export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
fi
mkdir -p "$RG5_WORK"
