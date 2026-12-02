#!/bin/bash
# RQ3 free generation for the MHA models (DeepSeek 1, CodeLlama 2) on a full A100, all
# conditions in one job (vLLM is reloaded per condition; the ledger skips finished targets,
# so a resubmission only fills gaps). GQA models run on Virya (scripts/virya/rq3_generate.sbatch).
#   sbatch --array=1,2 scripts/narval/rq3_generate.sbatch
#SBATCH --account=def-daslab
#SBATCH --job-name=rg5-rq3-gen
#SBATCH --gpus-per-node=a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=16:00:00
#SBATCH --output=%x-%A_%a.out

set -euo pipefail
cd "${RG5_ROOT:-$HOME/mechanistic-interpretability}"
source scripts/narval/env.sh
MODELS=(qwen25-coder-7b deepseek-coder-6.7b codellama-7b starcoder2-7b llama31-8b)
MODEL="${MODEL:-${MODELS[$SLURM_ARRAY_TASK_ID]}}"
export RG5_MAX_MODEL_LEN="${RG5_MAX_MODEL_LEN:-16384}"
CONDS="${CONDS:-rag cag kag cag+rag kag+rag kag+cag kag+cag+rag oracle noise3}"
for COND in $CONDS; do
    echo "node=$SLURMD_NODENAME model=$MODEL cond=$COND"
    python -m rg5.generate --model "$MODEL" --condition "$COND" \
        --targets study/targets_test.jsonl study/targets_dev.jsonl \
        --contexts "$RG5_WORK/rq3/contexts_test.jsonl" "$RG5_WORK/rq3/contexts_dev.jsonl" \
        --out "$RG5_WORK/rq3/generations/$COND"
done
