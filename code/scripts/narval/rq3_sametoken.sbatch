#!/bin/bash
# RQ3 same-token test (rg5.rq3.sametoken), one array task per model, with the RQ2 tuned lens.
# GQA models fit a100_4g.20gb; DeepSeek (1) and CodeLlama (2) need a full A100:
#   SPLIT=dev sbatch --array=0,3,4 scripts/narval/rq3_sametoken.sbatch
#   SPLIT=dev sbatch --array=1,2 --gpus-per-node=a100:1 scripts/narval/rq3_sametoken.sbatch
# SHARD=k/m splits a model's items over several jobs (rows are appended per shard file).
#SBATCH --account=def-daslab
#SBATCH --job-name=rg5-rq3-sametoken
#SBATCH --gpus-per-node=a100_4g.20gb:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=%x-%A_%a.out

set -euo pipefail
cd "${RG5_ROOT:-$HOME/mechanistic-interpretability}"
source scripts/narval/env.sh
SPLIT="${SPLIT:-dev}"
MODELS=(qwen25-coder-7b deepseek-coder-6.7b codellama-7b starcoder2-7b llama31-8b)
MODEL="${MODEL:-${MODELS[$SLURM_ARRAY_TASK_ID]}}"
echo "node=$SLURMD_NODENAME model=$MODEL split=$SPLIT shard=${SHARD:-}"
python -m rg5.rq3.sametoken run --model "$MODEL" \
    --cases "$RG5_WORK/rq3/$SPLIT/cases.jsonl" --contexts "${CONTEXTS:-$RG5_WORK/rq3/contexts_$SPLIT.jsonl}" \
    --gens "${GENS:-$RG5_WORK/study/generations}" --out "$RG5_WORK/rq3/$SPLIT/sametoken${TAG:-}" \
    --lens "${LENS:-$RG5_WORK/rq2/lens}" ${CONDS:+--conditions $CONDS} ${SHARD:+--shard $SHARD} \
    ${MAXLEN:+--max-len $MAXLEN} ${LIMIT:+--limit $LIMIT}
