#!/bin/bash
# RQ2a tuned lens (rg5.rq2.lens): train per-layer translators on TRAIN-pool source files,
# then read the RQ1 replay residuals (test, dev) with it. One array task per model.
#   sbatch scripts/narval/rq2_lens.sbatch                      (full)
#   MODEL=qwen25-coder-7b STEPS=50 VAL=5 OUT=$RG5_WORK/rq2/lens_smoke \
#       sbatch --array=0 --time=00:40:00 scripts/narval/rq2_lens.sbatch   (smoke)
#   TRAIN_REPOS=2000 STEPS=4000 VAL=200 OUT=$RG5_WORK/rq2/lens_full \
#       sbatch scripts/narval/rq2_lens.sbatch              (all train repos, longer run)
# Writes $OUT/<model>_lens.{pt,json} and $OUT/{test,dev}/<model>.jsonl.
#SBATCH --account=def-daslab
#SBATCH --job-name=rg5-rq2-lens
#SBATCH --array=0-4
#SBATCH --gpus-per-node=a100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=%x-%A_%a.out

set -euo pipefail
cd "${RG5_ROOT:-$HOME/mechanistic-interpretability}"
source scripts/narval/env.sh
MODELS=(qwen25-coder-7b deepseek-coder-6.7b codellama-7b starcoder2-7b llama31-8b)
MODEL="${MODEL:-${MODELS[$SLURM_ARRAY_TASK_ID]}}"
OUT="${OUT:-$RG5_WORK/rq2/lens}"
python -m rg5.rq2.lens train --model "$MODEL" --src "$RG5_WORK/study/src" --out "$OUT" \
    --steps "${STEPS:-2000}" --val-windows "${VAL:-100}" --train-repos "${TRAIN_REPOS:-400}"
for SPLIT in test dev; do
    python -m rg5.rq2.lens apply --model "$MODEL" --lens "$OUT" \
        --replay "$RG5_WORK/rq1/$SPLIT/replay" --out "$OUT/$SPLIT"
done
