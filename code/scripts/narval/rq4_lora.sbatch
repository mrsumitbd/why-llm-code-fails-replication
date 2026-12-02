#!/bin/bash
# RQ4c: LoRA on a layer band (rg5.rq4.lora train), one array task per model, then merge
# the adapter so rg5.generate can load the weights with vLLM (RG5_WEIGHTS).
# Needs $RG5_WORK/rq4/lora/data/<model>.jsonl (rg5.rq4.lora data).
#   VARIANT=targeted sbatch scripts/narval/rq4_lora.sbatch
#   VARIANT=all sbatch scripts/narval/rq4_lora.sbatch ; VARIANT=random sbatch ...
#   VARIANT=targeted LIMIT=64 sbatch --array=0 --time=00:30:00 scripts/narval/rq4_lora.sbatch  (smoke)
#SBATCH --account=def-daslab
#SBATCH --job-name=rg5-rq4-lora
#SBATCH --array=0-4
#SBATCH --gpus-per-node=a100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --output=%x-%A_%a.out

set -euo pipefail
cd "${RG5_ROOT:-$HOME/mechanistic-interpretability}"
source scripts/narval/env.sh
MODELS=(qwen25-coder-7b deepseek-coder-6.7b codellama-7b starcoder2-7b llama31-8b)
MODEL="${MODEL:-${MODELS[$SLURM_ARRAY_TASK_ID]}}"
VARIANT="${VARIANT:?VARIANT}"
OUT="${OUT:-$RG5_WORK/rq4/lora}"
HF_ID=$(python -c "from rg5 import models; print(models.get('$MODEL').hf_id)")
mkdir -p "$SLURM_TMPDIR/hf/hub"
cp -rL "$HF_HOME/hub/models--${HF_ID//\//--}" "$SLURM_TMPDIR/hf/hub/" 2>/dev/null || true  # some README/LICENSE links are dangling
export HF_HOME="$SLURM_TMPDIR/hf"
echo "node=$SLURMD_NODENAME model=$MODEL variant=$VARIANT"
python -m rg5.rq4.lora train --model "$MODEL" --variant "$VARIANT" --data "$OUT/data" \
    --out "$OUT" --merge ${LIMIT:+--limit $LIMIT}
