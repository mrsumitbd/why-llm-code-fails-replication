#!/bin/bash
# RQ2c attribute-exists probe on the main study (GPU): capture the residual stream before
# every labelled attribute name in the test+dev generations, then the nested probe against
# the log-probability baseline. One array task per model; run after rq2_attr_label.sbatch:
#   sbatch --dependency=afterok:<label job> scripts/narval/rq2_attrprobe.sbatch
# Writes $RG5_WORK/rq2/attrprobe/<model>_attr.jsonl, <model>_attr_probe.json.
#SBATCH --account=def-daslab
#SBATCH --job-name=rg5-rq2-attrprobe
#SBATCH --array=0-4
#SBATCH --gpus-per-node=a100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --time=04:30:00
#SBATCH --output=%x-%A_%a.out

set -euo pipefail
cd "${RG5_ROOT:-$HOME/mechanistic-interpretability}"
source scripts/narval/env.sh
MODELS=(qwen25-coder-7b deepseek-coder-6.7b codellama-7b starcoder2-7b llama31-8b)
MODEL="${MODEL:-${MODELS[$SLURM_ARRAY_TASK_ID]}}"
OUT="$RG5_WORK/rq2/attrprobe"
python -m rg5.rq1.attrprobe capture --model "$MODEL" --labels "$OUT/labels.jsonl" \
    --gens "$RG5_WORK/study/generations" --out "$OUT" ${LIMIT:+--limit $LIMIT}
python -m rg5.rq1.attrprobe probe --model "$MODEL" --out "$OUT"
