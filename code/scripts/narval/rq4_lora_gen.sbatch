#!/bin/bash
# RQ4c: generate the test and dev targets with merged LoRA weights (vLLM, RG5_WEIGHTS), then
# HumanEval/MBPP for the same weights. VARIANT=base runs only HumanEval/MBPP on the pinned
# base model (the targets' base generations are the main study's).
#   VARIANT=targeted sbatch scripts/narval/rq4_lora_gen.sbatch      (one task per model)
#   VARIANT=base sbatch scripts/narval/rq4_lora_gen.sbatch
#SBATCH --account=def-daslab
#SBATCH --job-name=rg5-rq4-lora-gen
#SBATCH --array=0-4
#SBATCH --gpus-per-node=a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=%x-%A_%a.out

set -euo pipefail
cd "${RG5_ROOT:-$HOME/mechanistic-interpretability}"
source scripts/narval/env.sh
MODELS=(qwen25-coder-7b deepseek-coder-6.7b codellama-7b starcoder2-7b llama31-8b)
MODEL="${MODEL:-${MODELS[$SLURM_ARRAY_TASK_ID]}}"
VARIANT="${VARIANT:?VARIANT}"
LORA="${LORA:-$RG5_WORK/rq4/lora}"
echo "node=$SLURMD_NODENAME model=$MODEL variant=$VARIANT"
if [[ "$VARIANT" == base ]]; then
    python -m rg5.rq4.general --model "$MODEL" --data "$RG5_WORK/rq4/general" \
        --out "$RG5_WORK/rq4/general/results" --tag base
    exit 0
fi
W="$LORA/$MODEL/$VARIANT/merged"
RG5_WEIGHTS="$W" python -m rg5.generate --model "$MODEL" --condition "rq4_lora_$VARIANT" \
    --targets study/targets_test.jsonl study/targets_dev.jsonl \
    --out "$RG5_WORK/rq4/generations/rq4_lora_$VARIANT"
python -m rg5.rq4.general --model "$MODEL" --data "$RG5_WORK/rq4/general" \
    --out "$RG5_WORK/rq4/general/results" --weights "$W" --tag "$VARIANT"
