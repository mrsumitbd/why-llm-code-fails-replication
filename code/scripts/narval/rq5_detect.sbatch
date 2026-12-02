#!/bin/bash
# RQ5 case C: readers (instruct models) read human and generated code for every frozen target.
#   sbatch --array=0,4 --gpus-per-node=a100_4g.20gb:1 scripts/narval/rq5_detect.sbatch   (GQA)
#   sbatch --array=1,2 --gpus-per-node=a100:1 scripts/narval/rq5_detect.sbatch           (MHA)
#SBATCH --account=def-daslab
#SBATCH --job-name=rg5-rq5-detect
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=%x-%A_%a.out
set -euo pipefail
cd "${RG5_ROOT:-$HOME/mechanistic-interpretability}"
source scripts/narval/env.sh
MODELS=(qwen25-coder-7b deepseek-coder-6.7b codellama-7b starcoder2-7b llama31-8b)
MODEL="${MODEL:-${MODELS[$SLURM_ARRAY_TASK_ID]}}"
for SPLIT in dev test; do
  python -m rg5.rq5.detect capture --model "$MODEL" --evals "$RG5_WORK/study/evals/$SPLIT.jsonl" \
      --gens "$RG5_WORK/study/generations" --targets "study/targets_$SPLIT.jsonl" \
      --max-len "${RG5_MAX_MODEL_LEN:-16384}" --out "$RG5_WORK/rq5/detect_$SPLIT"
done
