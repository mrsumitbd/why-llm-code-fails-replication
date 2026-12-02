#!/bin/bash
# RQ5 case A: standalone (no repository context) generations on a Virya MIG slice.
# Standalone prompts are short, so a 20 GB slice fits all five models at 8,192 tokens.
#   SPLIT=dev sbatch --array=0-4 scripts/virya/rq5_standalone.sbatch
#SBATCH --job-name=rg5-rq5-standalone
#SBATCH --partition=migs
#SBATCH --gres=gpu:2g.20gb:1
#SBATCH --exclude=virya5   # driver 575 is too old for the CUDA 13 torch that vllm 0.25 pulls
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:25:00    # short jobs start past other users' backfill reservations
#SBATCH --output=%x-%A_%a.out

set -euo pipefail
cd "${RG5_ROOT:-$HOME/mechanistic-interpretability}"
source scripts/virya/env.sh
MODELS=(qwen25-coder-7b deepseek-coder-6.7b codellama-7b starcoder2-7b llama31-8b)
MODEL="${MODEL:-${MODELS[$SLURM_ARRAY_TASK_ID]}}"
: "${SPLIT:?set SPLIT=dev or test}"
export RG5_MAX_MODEL_LEN="${RG5_MAX_MODEL_LEN:-8192}"
echo "node=$SLURMD_NODENAME model=$MODEL split=$SPLIT"
python -m rg5.rq5.standalone --model "$MODEL" --targets "study/targets_${SPLIT}.jsonl" \
    --out "$RG5_WORK/rq5/generations" ${LIMIT:+--limit $LIMIT}
