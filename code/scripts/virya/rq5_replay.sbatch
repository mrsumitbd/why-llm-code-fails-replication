#!/bin/bash
# RQ5: replay generations at the analysed tokens (rg5.rq1.replay: logit lens, DLA, residual
# stream at every layer) on a Virya MIG slice. Standalone prompts are short, so 20 GB fits
# every model.
#   CASES=$HOME/rg5/rq5/cases_dev.jsonl GENS=$HOME/rg5/rq5/generations OUT=$HOME/rg5/rq5/replay_dev \
#     sbatch --array=0-4 scripts/virya/rq5_replay.sbatch
#SBATCH --job-name=rg5-rq5-replay
#SBATCH --partition=migs
#SBATCH --gres=gpu:2g.20gb:1
#SBATCH --exclude=virya5
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:25:00
#SBATCH --output=%x-%A_%a.out

set -euo pipefail
cd "${RG5_ROOT:-$HOME/mechanistic-interpretability}"
source scripts/virya/env.sh
MODELS=(qwen25-coder-7b deepseek-coder-6.7b codellama-7b starcoder2-7b llama31-8b)
MODEL="${MODEL:-${MODELS[$SLURM_ARRAY_TASK_ID]}}"
: "${CASES:?}" "${GENS:?}" "${OUT:?}"
echo "node=$SLURMD_NODENAME model=$MODEL"
python -m rg5.rq1.replay --model "$MODEL" --cases "$CASES" --gens "$GENS" --out "$OUT"
