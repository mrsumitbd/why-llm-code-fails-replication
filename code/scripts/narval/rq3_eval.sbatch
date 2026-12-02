#!/bin/bash
# RQ3: run every conditioned generation against the target's covering tests (rg5.study.evaluate
# with its own --eval-dir, so rows never mix with the main study's). One task per repo of the
# targets file; finished gen_keys are skipped, so resubmitting after more conditions finish
# only fills gaps.
#   T=study/targets_test.jsonl; N=$(python -c "import json;print(len({json.loads(l)['repo'] for l in open('$T')}))")
#   sbatch --array=0-$((N-1))%100 --export=ALL,TARGETS=$T scripts/narval/rq3_eval.sbatch
# then: python -m rg5.study.evaluate collect --root $RG5_WORK/study --eval-dir $RG5_WORK/rq3/evals \
#           --targets $T --gens $RG5_WORK/rq3/generations/* --out $RG5_WORK/rq3/evals/$(basename $T .jsonl).jsonl
#SBATCH --account=def-daslab
#SBATCH --job-name=rg5-rq3-eval
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%A_%a.out

set -uo pipefail
cd "${RG5_ROOT:-$HOME/mechanistic-interpretability}"
source scripts/narval/env.sh
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
python -m rg5.study.evaluate run --root "$RG5_WORK/study" --eval-dir "$RG5_WORK/rq3/evals" \
    --targets "$TARGETS" --gens "$RG5_WORK"/rq3/generations/*/ --index "$SLURM_ARRAY_TASK_ID" \
    ${MODELS:+--models $MODELS}
