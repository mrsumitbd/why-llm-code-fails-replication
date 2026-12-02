#!/bin/bash
# RQ2b patching, step 2 (GPU): per-site and per-head patching + hint knockout, one array
# task per model. Run after rq2_patching_build.sbatch:
#   SPLIT=test sbatch --dependency=afterok:<build> scripts/narval/rq2_patching.sbatch
# Writes $RG5_WORK/rq2/$SPLIT/patching/<model>.jsonl.
#SBATCH --account=def-daslab
#SBATCH --job-name=rg5-rq2-patching
#SBATCH --array=0-4
#SBATCH --gpus-per-node=a100_4g.20gb:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=%x-%A_%a.out

set -euo pipefail
cd "${RG5_ROOT:-$HOME/mechanistic-interpretability}"
source scripts/narval/env.sh
SPLIT="${SPLIT:-test}"
MODELS=(qwen25-coder-7b deepseek-coder-6.7b codellama-7b starcoder2-7b llama31-8b)
MODEL="${MODEL:-${MODELS[$SLURM_ARRAY_TASK_ID]}}"
python -m rg5.rq2.patching run --model "$MODEL" \
    --cf "$RG5_WORK/rq2/$SPLIT/patching/counterfactuals.jsonl" \
    --gens "${GENS:-$RG5_WORK/study/generations}" --out "$RG5_WORK/rq2/$SPLIT/patching" \
    ${LIMIT:+--limit $LIMIT}
