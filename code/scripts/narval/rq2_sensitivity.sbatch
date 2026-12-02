#!/bin/bash
# RQ2 sensitivity without the memorised targets (study/memorised_targets.csv), CPU only:
# headline summaries with all - kept differences (rg5.rq2.sensitivity summary, test + dev),
# filtered copies of the ablate_v3 rows and the RQ1 token tables, and the per-model
# breakdown rerun on the filtered tables. Then submit separately:
#   ROWS=$RG5_WORK/rq2/sensitivity/ablate_v3_nomem sbatch scripts/narval/rq2_switch.sbatch
#   sbatch scripts/narval/rq2_attrprobe_nomem.sbatch
# Paths can be overridden with the env vars below. Writes $OUT/*.
#SBATCH --account=def-daslab
#SBATCH --job-name=rg5-rq2-sens
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=%x-%j.out

set -euo pipefail
cd "${RG5_ROOT:-$HOME/mechanistic-interpretability}"
source scripts/narval/env.sh
EXCL="${EXCL:-study/memorised_targets.csv}"
OUT="${OUT:-$RG5_WORK/rq2/sensitivity}"
LENS="${LENS:-$RG5_WORK/rq2/lens_full}"
ABL="${ABL:-$RG5_WORK/rq2/ablate_v3}"
RQ2="${RQ2:-$RG5_WORK/rq2}"           # <RQ2>/<split>/{attention,patching}
RQ1="${RQ1:-$RG5_WORK/rq1}"           # <RQ1>/<split>/{cases.jsonl,cases_attn.jsonl,mech_attn/tokens.csv}
EVALS="${EVALS:-$RG5_WORK/study/evals/testdev.jsonl}"
mkdir -p "$OUT"
for S in test dev; do
    opt=()
    [ -d "$LENS/$S" ] && [ -f "$RQ1/$S/cases.jsonl" ] && opt+=(--lens-rows "$LENS/$S" --cases "$RQ1/$S/cases.jsonl")
    [ -d "$RQ2/$S/attention" ] && [ -f "$RQ1/$S/cases_attn.jsonl" ] && opt+=(--attn-rows "$RQ2/$S/attention" --attn-cases "$RQ1/$S/cases_attn.jsonl")
    [ -d "$RQ2/$S/patching" ] && opt+=(--patch-rows "$RQ2/$S/patching")
    [ -d "$ABL" ] && opt+=(--ablate-rows "$ABL" --targets study/targets_test.jsonl study/targets_dev.jsonl)
    python -m rg5.rq2.sensitivity summary --exclude "$EXCL" --split "$S" --evals "$EVALS" \
        "${opt[@]}" --out "$OUT/summary_$S.json" > "$OUT/summary_$S.md"
    if [ -f "$RQ1/$S/mech_attn/tokens.csv" ]; then
        python -m rg5.rq2.sensitivity filter --exclude "$EXCL" --src "$RQ1/$S/mech_attn/tokens.csv" \
            --out "$OUT/tokens_nomem/$S"
        python -m rg5.rq2.permodel --tokens "$OUT/tokens_nomem/$S/tokens.csv" --split "$S" \
            --out "$OUT/permodel_nomem/$S"
    fi
done
python -m rg5.rq2.sensitivity filter --exclude "$EXCL" --src "$ABL" --out "$OUT/ablate_v3_nomem"
echo done
