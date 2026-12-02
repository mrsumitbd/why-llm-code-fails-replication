#!/bin/bash
# RQ5 case B: StarCoder2 query windows (file-context and standalone generations, original code).
#SBATCH --job-name=rg5-rq5-memoq
#SBATCH --partition=migs
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:25:00
#SBATCH --output=%x-%j.out
set -euo pipefail
cd "${RG5_ROOT:-$HOME/mechanistic-interpretability}"
source scripts/virya/env.sh
python -m rg5.rq5.memo queries --gens "$RG5_WORK/rq5/gens_fc" "$RG5_WORK/rq5/generations" \
    --targets study/targets_test.jsonl study/targets_dev.jsonl --out "$RG5_WORK/rq5/memo_queries.npz"
