#!/bin/bash
# RQ2c follow-up (CPU, one job for all five models): is the early difficulty signal the same
# in every model, does it encode graded difficulty, and what target properties does it track.
# Writes $RG5_WORK/rq1/early_study/direction.json.
#   sbatch scripts/narval/rq2_direction.sbatch
#SBATCH --account=def-daslab
#SBATCH --job-name=rg5-rq2-direction
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=03:00:00
#SBATCH --output=%x-%j.out

set -euo pipefail
cd "${RG5_ROOT:-$HOME/mechanistic-interpretability}"
source scripts/narval/env.sh
python -m rg5.rq2.direction --out "$RG5_WORK/rq1/early_study" \
    --targets study/targets_test.jsonl study/targets_dev.jsonl
