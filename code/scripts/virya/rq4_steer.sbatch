#!/bin/bash
# RQ4a steering arms (rg5.rq4.steer) on a Virya MIG slice, GQA models: qwen (0),
# starcoder2 (3), llama (4); DeepSeek and CodeLlama run on Narval (scripts/narval/rq4_steer.sbatch).
# Inputs mirrored from Narval: ~/rg5/rq4/dirs, ~/rg5/rq4/src. Outputs go to ~/rg5/rq4/generations
# and are synced back to Narval for evaluation.
#   ARM=gated ALPHA=2 THR=0.3 SPLIT=dev sbatch --array=0,3,4 scripts/virya/rq4_steer.sbatch
#SBATCH --job-name=rg5-rq4-steer
#SBATCH --partition=migs
#SBATCH --gres=gpu:2g.20gb:1
#SBATCH --exclude=virya5   # driver 575 is too old for the CUDA 13 torch
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=24:00:00
#SBATCH --output=%x-%A_%a.out

set -euo pipefail
cd "${RG5_ROOT:-$HOME/mechanistic-interpretability}"
source scripts/virya/env.sh
MODELS=(qwen25-coder-7b deepseek-coder-6.7b codellama-7b starcoder2-7b llama31-8b)
MODEL="${MODEL:-${MODELS[$SLURM_ARRAY_TASK_ID]}}"
ARM="${ARM:?ARM}"; ALPHA="${ALPHA:-2}"; THR="${THR:-0.3}"; GATE="${GATE:-probe}"
FIRE_RATE="${FIRE_RATE:-0.01}"; SPLIT="${SPLIT:-dev}"
COND="${COND:-rq4_${ARM}_a${ALPHA}_t${THR}}"
CFG=$(printf '{"arm":"%s","alpha":%s,"threshold":%s,"gate":"%s","fire_rate":%s,"dirs":"%s","src":"%s","seed":0}' \
      "$ARM" "$ALPHA" "$THR" "$GATE" "$FIRE_RATE" "$RG5_WORK/rq4/dirs" "$RG5_WORK/rq4/src")
echo "node=$SLURMD_NODENAME model=$MODEL cond=$COND cfg=$CFG"
python -m rg5.generate --model "$MODEL" --backend steer --steer "$CFG" --condition "$COND" \
    --targets study/targets_${SPLIT}.jsonl --out "$RG5_WORK/rq4/generations/$COND" \
    ${LIMIT:+--limit $LIMIT}
