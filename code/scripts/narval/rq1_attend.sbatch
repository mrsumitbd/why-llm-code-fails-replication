#!/bin/bash
# RQ1 attention readout at the located error and control tokens (late-layer attention masses
# on the emitted and the correct identifier), one array task per model.
# CASES must come from `python -m rg5.rq1.attend prep` (adds the correct name).
#   CASES=$RG5_WORK/rq1/test/cases_attn.jsonl GENS=$RG5_WORK/study/generations \
#       OUT=$RG5_WORK/rq1/test/attn sbatch --export=ALL scripts/narval/rq1_attend.sbatch
# Smoke test first: LIMIT=5 sbatch --export=ALL --array=0 --time=00:20:00 ...
#SBATCH --account=def-daslab
#SBATCH --job-name=rg5-rq1-attend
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
nvidia-smi --query-gpu=name,memory.total --format=csv
python -m rg5.rq1.attend run --model "$MODEL" --cases "$CASES" --gens "${GENS:-$RG5_WORK/study/generations}" \
    --out "${OUT:-$RG5_WORK/rq1/test/attn}" ${LIMIT:+--limit $LIMIT}
