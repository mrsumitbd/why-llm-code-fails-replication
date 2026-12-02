#!/bin/bash
# RQ4 confirmation: context-conditioned generation (vLLM) on the confirmation sample, same
# settings as RQ3 (16K window). One task per model; CONDS default kag and kag+cag+rag.
#SBATCH --account=def-daslab
#SBATCH --job-name=rg5-rq4-cgen
#SBATCH --array=0-4
#SBATCH --gpus-per-node=a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=%x-%A_%a.out
set -euo pipefail
cd "${RG5_ROOT:-$HOME/mechanistic-interpretability}"
source scripts/narval/env.sh
MODELS=(qwen25-coder-7b deepseek-coder-6.7b codellama-7b starcoder2-7b llama31-8b)
MODEL="${MODEL:-${MODELS[$SLURM_ARRAY_TASK_ID]}}"
export RG5_MAX_MODEL_LEN="${RG5_MAX_MODEL_LEN:-16384}"
W="$RG5_WORK/rq4/confirm"
for COND in ${CONDS:-kag kag+cag+rag}; do
    python -m rg5.generate --model "$MODEL" --condition "$COND" --targets "$W/targets_rq4confirm.jsonl" \
        --contexts "${CTX:-$W/contexts.jsonl}" --out "$W/generations/$COND"
done
