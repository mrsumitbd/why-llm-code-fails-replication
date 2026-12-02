#!/bin/bash
# RQ2c early-probe baseline: UniXcoder embedding of every test+dev prompt (GPU slice; the
# CPU attempt 9408131 timed out). Writes $RG5_WORK/rq1/early_study/unixcoder.npz.
#   sbatch scripts/narval/rq2_embed.sbatch
#SBATCH --account=def-daslab
#SBATCH --job-name=rg5-rq2-embed
#SBATCH --gpus-per-node=a100_4g.20gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=%x-%j.out

set -euo pipefail
cd "${RG5_ROOT:-$HOME/mechanistic-interpretability}"
source scripts/narval/env.sh
python -m rg5.rq1.embed --evals "$RG5_WORK/study/evals/testdev.jsonl" \
    --gens "$RG5_WORK/study/generations" --out "$RG5_WORK/rq1/early_study/unixcoder.npz"
