#!/bin/bash
# Greedy generation, one array task per model. Already-generated targets are skipped
# (ledger in $RG5_WORK/generations/<model>/), so resubmitting only fills gaps.
#   TARGETS=$RG5_WORK/pilot/targets.jsonl sbatch scripts/narval/generate.sbatch
# Main study (frozen test+dev targets, own ledger dir):
#   TARGETS="study/targets_test.jsonl study/targets_dev.jsonl" GEN_OUT=$RG5_WORK/study/generations \
#       sbatch --array=1,2 scripts/narval/generate.sbatch
# Only some targets (model,target_id CSV), e.g. the pilot's truncated ones:
#   ONLY=pilot/rerun/truncated.csv RG5_MAX_MODEL_LEN=16384 sbatch scripts/narval/generate.sbatch
#SBATCH --account=def-daslab
#SBATCH --job-name=rg5-generate
#SBATCH --array=0-4
#SBATCH --gpus-per-node=a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=%x-%A_%a.out

set -euo pipefail
cd "${RG5_ROOT:-$HOME/mechanistic-interpretability}"
source scripts/narval/env.sh
MODELS=(qwen25-coder-7b deepseek-coder-6.7b codellama-7b starcoder2-7b llama31-8b)
MODEL="${MODEL:-${MODELS[$SLURM_ARRAY_TASK_ID]}}"
nvidia-smi --query-gpu=name,memory.total --format=csv
python -m rg5.generate --model "$MODEL" \
    --targets ${TARGETS:-$RG5_WORK/pilot/targets.jsonl} \
    --out "${GEN_OUT:-$RG5_WORK/generations}" ${ONLY:+--only $ONLY}
