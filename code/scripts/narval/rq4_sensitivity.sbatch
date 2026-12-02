#!/bin/bash
# RQ4 headline numbers without the memorised targets (rg5.rq4.sensitivity), CPU.
#   sbatch scripts/narval/rq4_sensitivity.sbatch
#SBATCH --account=def-daslab
#SBATCH --job-name=rg5-rq4-sens
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=%x-%j.out
set -euo pipefail
cd "${RG5_ROOT:-$HOME/mechanistic-interpretability}"
source scripts/narval/env.sh
python -m rg5.rq4.sensitivity --work "$RG5_WORK" --memorised "$RG5_WORK/rq5/memorised_targets.json" \
    --out "$RG5_WORK/rq4/report/sensitivity_memorised.json"
