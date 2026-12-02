#!/bin/bash
# RQ2c attribute-exists probe refitted without the memorised targets (CPU; the captures in
# $RG5_WORK/rq2/attrprobe are reused). Writes <model>_attr_probe_nomem.json next to them.
#   sbatch scripts/narval/rq2_attrprobe_nomem.sbatch
#SBATCH --account=def-daslab
#SBATCH --job-name=rg5-rq2-attrprobe-nomem
#SBATCH --array=0-4
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=%x-%A_%a.out

set -euo pipefail
cd "${RG5_ROOT:-$HOME/mechanistic-interpretability}"
source scripts/narval/env.sh
MODELS=(qwen25-coder-7b deepseek-coder-6.7b codellama-7b starcoder2-7b llama31-8b)
MODEL="${MODEL:-${MODELS[$SLURM_ARRAY_TASK_ID]}}"
python -m rg5.rq1.attrprobe probe --model "$MODEL" --out "${ATTR:-$RG5_WORK/rq2/attrprobe}" \
    --exclude-targets "${EXCL:-study/memorised_targets.csv}" --tag _nomem
