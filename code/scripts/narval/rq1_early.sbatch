#!/bin/bash
# RQ1 pass/fail probe: capture early residual streams for every evaluated generation, then
# train grouped-CV probes. One array task per model. Writes $RG5_WORK/rq1/early/.
#   sbatch scripts/narval/rq1_early.sbatch
# Main study (test + dev evaluations in one file, own output dir):
#   EVALS=$RG5_WORK/study/evals/testdev.jsonl GENS=$RG5_WORK/study/generations \
#       OUT=$RG5_WORK/rq1/early_study sbatch --export=ALL scripts/narval/rq1_early.sbatch
#SBATCH --account=def-daslab
#SBATCH --job-name=rg5-rq1-early
#SBATCH --array=0-4
#SBATCH --gpus-per-node=a100_4g.20gb:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=%x-%A_%a.out

set -euo pipefail
cd "${RG5_ROOT:-$HOME/mechanistic-interpretability}"
source scripts/narval/env.sh
MODELS=(qwen25-coder-7b deepseek-coder-6.7b codellama-7b starcoder2-7b llama31-8b)
MODEL="${MODEL:-${MODELS[$SLURM_ARRAY_TASK_ID]}}"
OUT="${OUT:-$RG5_WORK/rq1/early}"
python -m rg5.rq1.early capture --model "$MODEL" --evals "${EVALS:-pilot/evaluations.jsonl.gz}" \
    --gens "${GENS:-pilot/generations}" --out "$OUT" ${LIMIT:+--limit $LIMIT}
python -m rg5.rq1.early probe --model "$MODEL" --out "$OUT"
