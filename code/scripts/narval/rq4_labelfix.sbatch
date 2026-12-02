#!/bin/bash
# RQ4: does the RQ2c labeller fix change RQ4's gate or direction? (rg5.rq4.labelfix, CPU)
#SBATCH --account=def-daslab
#SBATCH --job-name=rg5-rq4-labelfix
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=%x-%j.out
set -euo pipefail
cd "${RG5_ROOT:-$HOME/mechanistic-interpretability}"
source scripts/narval/env.sh
python -m rg5.rq4.labelfix --v1 "$RG5_WORK/rq2/attrprobe" --v2 "$RG5_WORK/rq2/attrprobe_v2" \
    --dirs "$RG5_WORK/rq4/dirs" --out "$RG5_WORK/rq4/report/labelfix.json"
