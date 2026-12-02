#!/bin/bash
# RQ1 pass/fail probe, unbiased estimate (CPU): layer chosen by inner CV per outer fold;
# repository bootstrap of probe+metadata vs metadata. Needs rq1_early.sbatch's capture.
#   sbatch scripts/narval/rq1_nested.sbatch
#SBATCH --account=def-daslab
#SBATCH --job-name=rg5-rq1-nested
#SBATCH --array=0-4
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=%x-%A_%a.out

set -euo pipefail
cd "${RG5_ROOT:-$HOME/mechanistic-interpretability}"
source scripts/narval/env.sh
MODELS=(qwen25-coder-7b deepseek-coder-6.7b codellama-7b starcoder2-7b llama31-8b)
MODEL="${MODEL:-${MODELS[$SLURM_ARRAY_TASK_ID]}}"
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
python -m rg5.rq1.early nested --model "$MODEL" --out "$RG5_WORK/rq1/early"
