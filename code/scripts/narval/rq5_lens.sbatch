#!/bin/bash
# RQ5: read an RQ5 replay's residuals with the RQ2a tuned lenses (lens_full). Apply only.
#   REPLAY=$RG5_WORK/rq5/replay_dev OUT=$RG5_WORK/rq5/lens_dev sbatch scripts/narval/rq5_lens.sbatch
#SBATCH --account=def-daslab
#SBATCH --job-name=rg5-rq5-lens
#SBATCH --array=0-4
#SBATCH --gpus-per-node=a100_4g.20gb:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=00:45:00
#SBATCH --output=%x-%A_%a.out
set -euo pipefail
cd "${RG5_ROOT:-$HOME/mechanistic-interpretability}"
source scripts/narval/env.sh
MODELS=(qwen25-coder-7b deepseek-coder-6.7b codellama-7b starcoder2-7b llama31-8b)
MODEL="${MODEL:-${MODELS[$SLURM_ARRAY_TASK_ID]}}"
: "${REPLAY:?}" "${OUT:?}"
python -m rg5.rq2.lens apply --model "$MODEL" --lens "$RG5_WORK/rq2/lens_full" --replay "$REPLAY" --out "$OUT"
