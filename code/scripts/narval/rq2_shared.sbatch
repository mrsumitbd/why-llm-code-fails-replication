#!/bin/bash
# RQ2c shared-difficulty vs own-knowledge test (CPU), one array task per subject model.
# Reads $RG5_WORK/rq1/early_study/<model>_early.{npy,jsonl}; writes <model>_shared.json there.
#   sbatch scripts/narval/rq2_shared.sbatch
#SBATCH --account=def-daslab
#SBATCH --job-name=rg5-rq2-shared
#SBATCH --array=0-4
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=%x-%A_%a.out

set -euo pipefail
cd "${RG5_ROOT:-$HOME/mechanistic-interpretability}"
source scripts/narval/env.sh
MODELS=(qwen25-coder-7b deepseek-coder-6.7b codellama-7b starcoder2-7b llama31-8b)
MODEL="${MODEL:-${MODELS[$SLURM_ARRAY_TASK_ID]}}"
python -m rg5.rq2.shared --model "$MODEL" --out "$RG5_WORK/rq1/early_study" \
    --targets study/targets_test.jsonl study/targets_dev.jsonl
