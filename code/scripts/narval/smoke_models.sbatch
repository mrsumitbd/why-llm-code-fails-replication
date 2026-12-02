#!/bin/bash
# GPU smoke test, one array task per model:  sbatch scripts/narval/smoke_models.sbatch
#SBATCH --account=def-daslab
#SBATCH --job-name=rg5-smoke-models
#SBATCH --array=0-4
#SBATCH --gpus-per-node=a100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=%x-%A_%a.out

set -euo pipefail
cd "${RG5_ROOT:-$HOME/mechanistic-interpretability}"
source scripts/narval/env.sh
MODELS=(qwen25-coder-7b deepseek-coder-6.7b codellama-7b starcoder2-7b llama31-8b)
nvidia-smi --query-gpu=name,memory.total --format=csv
python -m rg5.smoke --model "${MODELS[$SLURM_ARRAY_TASK_ID]}" --out "$RG5_WORK/smoke"
