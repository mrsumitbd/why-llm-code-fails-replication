#!/bin/bash
# RQ3 free generation under one context condition (rg5.rq3.prompts) on a Virya MIG slice,
# GQA models: qwen (0), starcoder2 (3), llama (4). DeepSeek and CodeLlama need 40 GB (Narval).
#   COND=kag sbatch --array=0,3,4 scripts/virya/rq3_generate.sbatch
#SBATCH --job-name=rg5-rq3-gen
#SBATCH --partition=migs
#SBATCH --gres=gpu:2g.20gb:1
#SBATCH --exclude=virya5   # driver 575 is too old for the CUDA 13 torch that vllm 0.25 pulls
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=%x-%A_%a.out

set -euo pipefail
cd "${RG5_ROOT:-$HOME/mechanistic-interpretability}"
source scripts/virya/env.sh
MODELS=(qwen25-coder-7b deepseek-coder-6.7b codellama-7b starcoder2-7b llama31-8b)
MODEL="${MODEL:-${MODELS[$SLURM_ARRAY_TASK_ID]}}"
: "${COND:?set COND}"
export RG5_MAX_MODEL_LEN="${RG5_MAX_MODEL_LEN:-16384}"
[[ "$MODEL" == llama31-8b ]] && export RG5_GPU_MEM_UTIL="${RG5_GPU_MEM_UTIL:-0.95}"
echo "node=$SLURMD_NODENAME model=$MODEL cond=$COND"
python -m rg5.generate --model "$MODEL" --condition "$COND" \
    --targets study/targets_test.jsonl study/targets_dev.jsonl \
    --contexts "$RG5_WORK/rq3/contexts_test.jsonl" "$RG5_WORK/rq3/contexts_dev.jsonl" \
    --out "$RG5_WORK/rq3/generations${TAG:-}/$COND" ${LIMIT:+--limit $LIMIT}
