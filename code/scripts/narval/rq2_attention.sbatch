#!/bin/bash
# RQ2b attention knockout (controls) and steering (wrong-name errors), one array task per
# model. Needs runs/rq1/$SPLIT/cases_attn.jsonl (rg5.rq1.attend prep). Writes
# $RG5_WORK/rq2/$SPLIT/attention/<model>.jsonl.
#   SPLIT=test sbatch scripts/narval/rq2_attention.sbatch
#SBATCH --account=def-daslab
#SBATCH --job-name=rg5-rq2-attention
#SBATCH --array=0-4
#SBATCH --gpus-per-node=a100_4g.20gb:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --time=05:00:00
#SBATCH --output=%x-%A_%a.out

set -euo pipefail
cd "${RG5_ROOT:-$HOME/mechanistic-interpretability}"
source scripts/narval/env.sh
SPLIT="${SPLIT:-test}"
MODELS=(qwen25-coder-7b deepseek-coder-6.7b codellama-7b starcoder2-7b llama31-8b)
MODEL="${MODEL:-${MODELS[$SLURM_ARRAY_TASK_ID]}}"
python -m rg5.rq2.attention run --model "$MODEL" \
    --cases "${CASES:-$RG5_WORK/rq1/$SPLIT/cases_attn.jsonl}" \
    --gens "${GENS:-$RG5_WORK/study/generations}" --out "$RG5_WORK/rq2/$SPLIT/attention" \
    ${LIMIT:+--limit $LIMIT} ${RESUME:+--resume}
