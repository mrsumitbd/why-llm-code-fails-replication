#!/bin/bash
# RQ2c causal test of the attribute-exists direction (rg5.rq2.ablate): cross-fitted
# difference-in-means directions from the attrprobe captures, then one-token edited runs at
# the position that emits each attribute name (missing reads + 400 sampled existing reads).
# Needs $RG5_WORK/rq2/attrprobe/<model>_attr.{npy,jsonl}, _attr_probe.json, labels.jsonl.
#   sbatch scripts/narval/rq2_ablate.sbatch            (all five; LIMIT=5 for a smoke test)
#   ALPHAS="0.5 1 1.5 2 3" OUT=$RG5_WORK/rq2/ablate_v3 sbatch scripts/narval/rq2_ablate.sbatch
#                                                      (finer dose-response grid)
# Writes $RG5_WORK/rq2/ablate/<model>_directions.npz and <model>.jsonl.
#SBATCH --account=def-daslab
#SBATCH --job-name=rg5-rq2-ablate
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
ATTR="${ATTR:-$RG5_WORK/rq2/attrprobe}"
OUT="${OUT:-$RG5_WORK/rq2/ablate}"
python -m rg5.rq2.ablate directions --model "$MODEL" --attr "$ATTR" --out "$OUT"
python -m rg5.rq2.ablate run --model "$MODEL" --attr "$ATTR" --gens "$RG5_WORK/study/generations" \
    --out "$OUT" ${LIMIT:+--limit $LIMIT} ${RESUME:+--resume} ${ALPHAS:+--alphas $ALPHAS}
