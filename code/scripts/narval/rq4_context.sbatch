#!/bin/bash
# RQ4 confirmation: RQ3 context segments for a targets file (rg5.rq3.context build, CPU).
#   TARGETS=$RG5_WORK/rq4/confirm/targets_rq4confirm.jsonl OUT=$RG5_WORK/rq4/confirm/contexts.jsonl \
#       sbatch scripts/narval/rq4_context.sbatch
#SBATCH --account=def-daslab
#SBATCH --job-name=rg5-rq4-ctx
#SBATCH --cpus-per-task=2
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=%x-%j.out
set -euo pipefail
cd "${RG5_ROOT:-$HOME/mechanistic-interpretability}"
source scripts/narval/env.sh
python -m rg5.rq3.context build --targets "$TARGETS" --src "$RG5_WORK/study/src" --out "$OUT"
