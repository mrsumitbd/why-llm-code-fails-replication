#!/bin/bash
# RQ4c: SFT examples from training-pool targets for all five models (CPU, one pass).
#   sbatch scripts/narval/rq4_lora_data.sbatch
#SBATCH --account=def-daslab
#SBATCH --job-name=rg5-rq4-lora-data
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --output=%x-%j.out

set -euo pipefail
cd "${RG5_ROOT:-$HOME/mechanistic-interpretability}"
source scripts/narval/env.sh
python -m rg5.rq4.lora data \
    --models qwen25-coder-7b deepseek-coder-6.7b codellama-7b starcoder2-7b llama31-8b \
    --candidates "$RG5_WORK/study/candidates" --repos study/repos.csv \
    --out "$RG5_WORK/rq4/lora/data" ${PER_REPO:+--per-repo $PER_REPO}
