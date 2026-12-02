#!/bin/bash
# RQ1 replay (teacher forcing) at the located error and control tokens, one array task per
# model. Writes $RG5_WORK/rq1/replay/<model>.jsonl and <model>_resid.npy.
#   sbatch scripts/narval/rq1_replay.sbatch
# Main study (test cases from rg5.rq1.locate, own output dir):
#   CASES=$RG5_WORK/rq1/test/cases.jsonl GENS=$RG5_WORK/study/generations OUT=$RG5_WORK/rq1/test/replay \
#       sbatch --export=ALL --time=03:00:00 scripts/narval/rq1_replay.sbatch
#SBATCH --account=def-daslab
#SBATCH --job-name=rg5-rq1-replay
#SBATCH --array=0-4
#SBATCH --gpus-per-node=a100_4g.20gb:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --output=%x-%A_%a.out

set -euo pipefail
cd "${RG5_ROOT:-$HOME/mechanistic-interpretability}"
source scripts/narval/env.sh
MODELS=(qwen25-coder-7b deepseek-coder-6.7b codellama-7b starcoder2-7b llama31-8b)
MODEL="${MODEL:-${MODELS[$SLURM_ARRAY_TASK_ID]}}"
nvidia-smi --query-gpu=name,memory.total --format=csv
python -m rg5.rq1.replay --model "$MODEL" \
    --cases "${CASES:-pilot/rq1/cases.jsonl}" \
    --gens "${GENS:-pilot/generations}" --out "${OUT:-$RG5_WORK/rq1/replay}" ${LIMIT:+--limit $LIMIT}
