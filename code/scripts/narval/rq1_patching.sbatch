#!/bin/bash
# RQ1 activation patching with counterfactual prompts (wrong-name errors), one array task
# per model. Writes $RG5_WORK/rq1/patching/<model>.jsonl.
#   sbatch scripts/narval/rq1_patching.sbatch
#SBATCH --account=def-daslab
#SBATCH --job-name=rg5-rq1-patching
#SBATCH --array=0-4
#SBATCH --gpus-per-node=a100_4g.20gb:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --output=%x-%A_%a.out

set -euo pipefail
cd "${RG5_ROOT:-$HOME/mechanistic-interpretability}"
source scripts/narval/env.sh
MODELS=(qwen25-coder-7b deepseek-coder-6.7b codellama-7b starcoder2-7b llama31-8b)
MODEL="${MODEL:-${MODELS[$SLURM_ARRAY_TASK_ID]}}"
python -m rg5.rq1.patching run --model "$MODEL" --cf pilot/rq1/patching/counterfactuals.jsonl \
    --gens "${GENS:-pilot/generations}" --out "$RG5_WORK/rq1/patching"
