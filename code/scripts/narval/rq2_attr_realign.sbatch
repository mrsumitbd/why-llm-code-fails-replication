#!/bin/bash
# RQ2c after a labelling-rule change (CPU): carry the captured residual states of the old
# labels over to the new ones (rg5.rq1.attrprobe realign, no re-capture), then refit the
# nested probe, also without the memorised targets. One array task per model.
#   NEW=$RG5_WORK/rq2/attrprobe_v2 sbatch --dependency=afterok:<label job> \
#       scripts/narval/rq2_attr_realign.sbatch
# Needs $NEW/labels.jsonl (rq2_attr_label.sbatch with OUT=$NEW). Writes $NEW/<model>_attr.*,
# <model>_attr_uncaptured.jsonl, <model>_attr_probe.json and <model>_attr_probe_nomem.json.
#SBATCH --account=def-daslab
#SBATCH --job-name=rg5-rq2-attr-realign
#SBATCH --array=0-4
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=%x-%A_%a.out

set -euo pipefail
cd "${RG5_ROOT:-$HOME/mechanistic-interpretability}"
source scripts/narval/env.sh
MODELS=(qwen25-coder-7b deepseek-coder-6.7b codellama-7b starcoder2-7b llama31-8b)
MODEL="${MODEL:-${MODELS[$SLURM_ARRAY_TASK_ID]}}"
OLD="${OLD:-$RG5_WORK/rq2/attrprobe}"
NEW="${NEW:?set NEW to the relabelled attrprobe dir}"
python -m rg5.rq1.attrprobe realign --model "$MODEL" --old-labels "$OLD/labels.jsonl" \
    --labels "$NEW/labels.jsonl" --old-dir "$OLD" --out "$NEW"
python -m rg5.rq1.attrprobe probe --model "$MODEL" --out "$NEW"
python -m rg5.rq1.attrprobe probe --model "$MODEL" --out "$NEW" \
    --exclude-targets study/memorised_targets.csv --tag _nomem
