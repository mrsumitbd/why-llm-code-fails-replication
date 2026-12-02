#!/bin/bash
# RQ3 same-token test (rg5.rq3.sametoken) on Virya MIG 2g.20gb, GQA models.
#   SPLIT=dev MODEL=qwen25-coder-7b sbatch scripts/virya/rq3_sametoken.sbatch
#   (array index picks the model when MODEL is unset: 0 qwen, 3 starcoder2, 4 llama)
#SBATCH --job-name=rg5-rq3-sametoken
#SBATCH --partition=migs
#SBATCH --gres=gpu:2g.20gb:1
#SBATCH --exclude=virya5   # driver 575 is too old for the CUDA 13 torch
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=05:00:00
#SBATCH --output=%x-%j.out

set -euo pipefail
cd "${RG5_ROOT:-$HOME/mechanistic-interpretability}"
source scripts/virya/env.sh
SPLIT="${SPLIT:-dev}"
MODELS=(qwen25-coder-7b deepseek-coder-6.7b codellama-7b starcoder2-7b llama31-8b)
MODEL="${MODEL:-${MODELS[${SLURM_ARRAY_TASK_ID:-0}]}}"
echo "node=$SLURMD_NODENAME model=$MODEL split=$SPLIT shard=${SHARD:-}"
python -m rg5.rq3.sametoken run --model "$MODEL" \
    --cases "$RG5_WORK/rq3/$SPLIT/cases.jsonl" --contexts "$RG5_WORK/rq3/contexts_$SPLIT.jsonl" \
    --gens "${GENS:-$RG5_WORK/study/generations}" --out "$RG5_WORK/rq3/$SPLIT/sametoken${TAG:-}" \
    ${LENS:+--lens $LENS} ${CONDS:+--conditions $CONDS} ${SHARD:+--shard $SHARD} \
    ${MAXLEN:+--max-len $MAXLEN} ${LIMIT:+--limit $LIMIT}
