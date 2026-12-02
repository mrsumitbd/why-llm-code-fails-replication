#!/bin/bash
# RQ2b patching, step 1 (CPU): counterfactual prompts for test and dev wrong-name cases.
# Writes $RG5_WORK/rq2/{test,dev}/patching/counterfactuals.jsonl.
#   sbatch scripts/narval/rq2_patching_build.sbatch
#SBATCH --account=def-daslab
#SBATCH --job-name=rg5-rq2-patch-build
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=%x-%j.out

set -euo pipefail
cd "${RG5_ROOT:-$HOME/mechanistic-interpretability}"
source scripts/narval/env.sh
for SPLIT in test dev; do
    python -m rg5.rq2.patching build --cases "$RG5_WORK/rq1/$SPLIT/cases_attn.jsonl" \
        --targets "study/targets_$SPLIT.jsonl" --gens "$RG5_WORK/study/generations" \
        --src "$RG5_WORK/study/src" --out "$RG5_WORK/rq2/$SPLIT/patching/counterfactuals.jsonl"
done
