#!/bin/bash
# RQ4c mechanism (rg5.rq4.mechanism run): RQ1 test cases replayed through base and LoRA weights.
#   sbatch scripts/narval/rq4_mechanism.sbatch            (one task per model)
#   LIMIT=20 sbatch --array=0 --time=00:40:00 scripts/narval/rq4_mechanism.sbatch   (smoke)
#SBATCH --account=def-daslab
#SBATCH --job-name=rg5-rq4-mech
#SBATCH --array=0-4
#SBATCH --gpus-per-node=a100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=%x-%A_%a.out

set -euo pipefail
cd "${RG5_ROOT:-$HOME/mechanistic-interpretability}"
source scripts/narval/env.sh
MODELS=(qwen25-coder-7b deepseek-coder-6.7b codellama-7b starcoder2-7b llama31-8b)
MODEL="${MODEL:-${MODELS[$SLURM_ARRAY_TASK_ID]}}"
HF_ID=$(python -c "from rg5 import models; print(models.get('$MODEL').hf_id)")
mkdir -p "$SLURM_TMPDIR/hf/hub"
cp -rL "$HF_HOME/hub/models--${HF_ID//\//--}" "$SLURM_TMPDIR/hf/hub/" 2>/dev/null || true
export HF_HOME="$SLURM_TMPDIR/hf"
python -m rg5.rq4.mechanism run --model "$MODEL" --cases runs/rq3/test/cases.jsonl \
    --gens "$RG5_WORK/study/generations" --lora "$RG5_WORK/rq4/lora" \
    --out "${OUT:-$RG5_WORK/rq4/mechanism}" ${LIMIT:+--limit $LIMIT}
