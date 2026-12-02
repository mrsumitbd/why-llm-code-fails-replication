#!/bin/bash
# RQ2c early-probe baselines (CPU): UniXcoder embedding and the other study models' own
# prompt_last states vs each model's probe. One array task per model. Run after
# rq2_embed.sbatch:
#   sbatch --dependency=afterok:<embed job> scripts/narval/rq2_baselines.sbatch
# Writes $RG5_WORK/rq1/early_study/<model>_baselines.json.
#SBATCH --account=def-daslab
#SBATCH --job-name=rg5-rq2-baselines
#SBATCH --array=0-4
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=%x-%A_%a.out

set -euo pipefail
cd "${RG5_ROOT:-$HOME/mechanistic-interpretability}"
source scripts/narval/env.sh
MODELS=(qwen25-coder-7b deepseek-coder-6.7b codellama-7b starcoder2-7b llama31-8b)
MODEL="${MODEL:-${MODELS[$SLURM_ARRAY_TASK_ID]}}"
OTHERS=$(IFS=,; echo "${MODELS[*]}")
OUT="$RG5_WORK/rq1/early_study"
python -m rg5.rq1.early baselines --model "$MODEL" --gens "$RG5_WORK/study/generations" \
    --out "$OUT" --embed "$OUT/unixcoder.npz" --others "$OTHERS" \
    --targets study/targets_test.jsonl study/targets_dev.jsonl
