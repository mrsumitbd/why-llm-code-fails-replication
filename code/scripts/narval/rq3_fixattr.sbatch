#!/bin/bash
# RQ3 fix/break attribution on free generation (rg5.rq3.fixattr + rg5.rq3.sametoken), one
# array task per model: build divergence-point cases from the conditioned generations and the
# RQ3 oracle, then run the same-token machinery per condition C on none, C and matched noise.
#   SPLIT=dev sbatch --array=0-4 scripts/narval/rq3_fixattr.sbatch
#SBATCH --account=def-daslab
#SBATCH --job-name=rg5-rq3-fixattr
#SBATCH --gpus-per-node=a100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=%x-%A_%a.out

set -euo pipefail
cd "${RG5_ROOT:-$HOME/mechanistic-interpretability}"
source scripts/narval/env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
SPLIT="${SPLIT:-dev}"
MODELS=(qwen25-coder-7b deepseek-coder-6.7b codellama-7b starcoder2-7b llama31-8b)
MODEL="${MODEL:-${MODELS[$SLURM_ARRAY_TASK_ID]}}"
OUT="$RG5_WORK/rq3/$SPLIT/fixattr"
echo "node=$SLURMD_NODENAME model=$MODEL split=$SPLIT"
# cases are built once (resume keys on case numbers). REFRESH=1 rebuilds them in a scratch
# dir and replaces only the conditions whose cases changed (their rows are recomputed).
if [ -n "${REFRESH:-}" ]; then
    TMP="$OUT/_refresh"; rm -rf "$TMP/$MODEL"
    python -m rg5.rq3.fixattr prep --model "$MODEL" --targets "study/targets_$SPLIT.jsonl" \
        --base-gens "$RG5_WORK/study/generations" --cond-gens "$RG5_WORK/rq3/generations" \
        --base-evals "$RG5_WORK/study/evals/$SPLIT.jsonl" --cond-evals "$RG5_WORK/rq3/evals/targets_$SPLIT" \
        --contexts "$RG5_WORK/rq3/contexts_$SPLIT.jsonl" --out "$TMP"
    for f in "$TMP/$MODEL"/*.jsonl; do
        C=$(basename "$f" .jsonl)
        if ! cmp -s "$f" "$OUT/$MODEL/$C.jsonl"; then
            echo "refresh: $C changed"; cp "$f" "$OUT/$MODEL/$C.jsonl"; rm -rf "$OUT/$MODEL/rows_$C"
        fi
    done
    cp "$TMP/$MODEL/stats.json" "$OUT/$MODEL/stats.json"
fi
[ -f "$OUT/$MODEL/stats.json" ] || python -m rg5.rq3.fixattr prep --model "$MODEL" --targets "study/targets_$SPLIT.jsonl" \
    --base-gens "$RG5_WORK/study/generations" --cond-gens "$RG5_WORK/rq3/generations" \
    --base-evals "$RG5_WORK/study/evals/$SPLIT.jsonl" --cond-evals "$RG5_WORK/rq3/evals/targets_$SPLIT" \
    --contexts "$RG5_WORK/rq3/contexts_$SPLIT.jsonl" --out "$OUT"
for f in "$OUT/$MODEL"/*.jsonl; do
    C=$(basename "$f" .jsonl)
    case "$C" in
        noise*) CONDS="none,$C" ;;
        oracle) CONDS="none,oracle,noise1" ;;
        *) K=$(( $(tr -cd '+' <<< "$C" | wc -c) + 1 )); CONDS="none,$C,noise$K" ;;
    esac
    python -m rg5.rq3.sametoken run --model "$MODEL" --cases "$f" \
        --contexts "$RG5_WORK/rq3/contexts_$SPLIT.jsonl" --gens "$RG5_WORK/study/generations" \
        --out "$OUT/$MODEL/rows_$C" --lens "$RG5_WORK/rq2/lens" --conditions "$CONDS"
done
