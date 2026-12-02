#!/bin/bash
# Greedy generation on a Virya A100 MIG slice (2g.20gb, virya5/6), one array task per model.
# virya3 (full A100) is no longer in Slurm; V100s (phys) lack bf16. 20 GB fits the GQA
# models: qwen (0), starcoder2 (3), llama (4, with an 8192 context; no pilot prompt exceeds it).
# Same ledger as Narval: already-generated targets in $RG5_WORK/generations/<model>/ are skipped.
#   TARGETS=$HOME/rg5/pilot/targets.jsonl sbatch scripts/virya/generate.sbatch
#SBATCH --job-name=rg5-generate
#SBATCH --partition=migs
#SBATCH --gres=gpu:2g.20gb:1
#SBATCH --exclude=virya5   # driver 575 is too old for the CUDA 13 torch that vllm 0.25 pulls
#SBATCH --array=0,3,4
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:25:00
#SBATCH --output=%x-%A_%a.out

set -euo pipefail
cd "${RG5_ROOT:-$HOME/mechanistic-interpretability}"
source scripts/virya/env.sh
MODELS=(qwen25-coder-7b deepseek-coder-6.7b codellama-7b starcoder2-7b llama31-8b)
MODEL="${MODEL:-${MODELS[$SLURM_ARRAY_TASK_ID]}}"
if [[ "$MODEL" == llama31-8b ]]; then
    export RG5_MAX_MODEL_LEN="${RG5_MAX_MODEL_LEN:-8192}" RG5_GPU_MEM_UTIL="${RG5_GPU_MEM_UTIL:-0.95}"
fi
echo "node=$SLURMD_NODENAME gpus=${CUDA_VISIBLE_DEVICES:-} model=$MODEL"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
python -m rg5.generate --model "$MODEL" \
    --targets ${TARGETS:-$RG5_WORK/pilot/targets.jsonl} \
    --out "${GEN_OUT:-$RG5_WORK/generations}"
