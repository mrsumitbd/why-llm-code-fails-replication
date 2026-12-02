#!/bin/bash
# RQ2c review check: non-linear (MLP) probe vs the linear attribute-exists probe, same reads,
# folds and layers (rg5.rq2.nonlinear, CPU). One array task per model.
#   sbatch scripts/narval/rq2_nonlinear.sbatch
# Writes $ATTR/<model>_attr_nonlinear.json (ATTR defaults to the corrected-label probe dir).
#SBATCH --account=def-daslab
#SBATCH --job-name=rg5-rq2-nonlinear
#SBATCH --array=0-4
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=%x-%A_%a.out

set -euo pipefail
cd "${RG5_ROOT:-$HOME/mechanistic-interpretability}"
source scripts/narval/env.sh
MODELS=(qwen25-coder-7b deepseek-coder-6.7b codellama-7b starcoder2-7b llama31-8b)
MODEL="${MODEL:-${MODELS[$SLURM_ARRAY_TASK_ID]}}"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
python -m rg5.rq2.nonlinear --model "$MODEL" --attr "${ATTR:-$RG5_WORK/rq2/attrprobe_v2}"
