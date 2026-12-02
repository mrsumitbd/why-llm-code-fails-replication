#!/bin/bash
# RQ4a: greedy generation with the attribute-exists direction (rg5.rq4.steer), one array
# task per model, HF hooks (not vLLM), on a full A100 (16K-token MHA prompts OOM on MIG).
# Needs $RG5_WORK/rq4/dirs/<model>_{directions,probe}.npz and _repo_fold.json (rg5.rq4.tune,
# rg5.rq4.steer folds). The ledger skips finished targets, so resubmitting fills gaps.
#   ARM=gated ALPHA=2 THR=0.3 SPLIT=dev sbatch scripts/narval/rq4_steer.sbatch
#   ARM=detect COND=rq4_detect SPLIT=dev sbatch scripts/narval/rq4_steer.sbatch
#       (never edits, records the probe at every decision point: the HF-backend control
#        every steered arm is paired with, and the trigger for probe-triggered retrieval)
#SBATCH --account=def-daslab
#SBATCH --job-name=rg5-rq4-steer
#SBATCH --array=0-4
#SBATCH --gpus-per-node=a100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=%x-%A_%a.out

set -euo pipefail
cd "${RG5_ROOT:-$HOME/mechanistic-interpretability}"
source scripts/narval/env.sh
MODELS=(qwen25-coder-7b deepseek-coder-6.7b codellama-7b starcoder2-7b llama31-8b)
MODEL="${MODEL:-${MODELS[$SLURM_ARRAY_TASK_ID]}}"
ARM="${ARM:?ARM}"; ALPHA="${ALPHA:-2}"; THR="${THR:-0.3}"; GATE="${GATE:-probe}"
FIRE_RATE="${FIRE_RATE:-0.01}"; SPLIT="${SPLIT:-dev}"
COND="${COND:-rq4_${ARM}_a${ALPHA}_t${THR}}"
CFG=$(printf '{"arm":"%s","alpha":%s,"threshold":%s,"gate":"%s","fire_rate":%s,"dirs":"%s","src":"%s","seed":0}' \
      "$ARM" "$ALPHA" "$THR" "$GATE" "$FIRE_RATE" "${DIRS:-$RG5_WORK/rq4/dirs}" "$RG5_WORK/rq4/src")
# Reading weights from /scratch through safetensors mmap took 20+ min; copy them to local disk.
HF_ID=$(python -c "from rg5 import models; print(models.get('$MODEL').hf_id)")
mkdir -p "$SLURM_TMPDIR/hf/hub"
cp -rL "$HF_HOME/hub/models--${HF_ID//\//--}" "$SLURM_TMPDIR/hf/hub/" 2>/dev/null || true  # some README/LICENSE links are dangling
export HF_HOME="$SLURM_TMPDIR/hf"
echo "node=$SLURMD_NODENAME model=$MODEL cond=$COND cfg=$CFG"
python -m rg5.generate --model "$MODEL" --backend steer --steer "$CFG" --condition "$COND" \
    --targets "${TARGETS:-study/targets_${SPLIT}.jsonl}" --out "${GEN_ROOT:-$RG5_WORK/rq4/generations}/$COND" \
    ${LIMIT:+--limit $LIMIT}
