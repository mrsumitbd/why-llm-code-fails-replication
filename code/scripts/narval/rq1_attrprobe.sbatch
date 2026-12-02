#!/bin/bash
# RQ2c "attribute exists" probe: capture the residual stream before every statically
# labelled attribute name in the pilot generations, then run the nested probe against the
# log-probability baseline. One array task per model. Writes $RG5_WORK/rq1/attrprobe/.
#   sbatch scripts/narval/rq1_attrprobe.sbatch
#SBATCH --account=def-daslab
#SBATCH --job-name=rg5-rq2c-attr
#SBATCH --array=0-4
#SBATCH --gpus-per-node=a100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=%x-%A_%a.out

set -euo pipefail
cd "${RG5_ROOT:-$HOME/mechanistic-interpretability}"
source scripts/narval/env.sh
MODELS=(qwen25-coder-7b deepseek-coder-6.7b codellama-7b starcoder2-7b llama31-8b)
MODEL="${MODEL:-${MODELS[$SLURM_ARRAY_TASK_ID]}}"
OUT="$RG5_WORK/rq1/attrprobe"
python -m rg5.rq1.attrprobe capture --model "$MODEL" --labels pilot/rq1/attrprobe/labels.jsonl \
    --gens "${GENS:-pilot/generations}" --out "$OUT" ${LIMIT:+--limit $LIMIT}
python -m rg5.rq1.attrprobe probe --model "$MODEL" --out "$OUT"
