#!/bin/bash
# Main-study evaluation: every generation of a targets file, against the target's covering
# tests in the repo's offline Apptainer env (rg5.study.evaluate). One task per repo of the
# targets file; finished gen_keys are skipped, so resubmitting fills gaps (e.g. after more
# models have generated).
#   T=study/targets_test.jsonl; N=$(python -c "import json;print(len({json.loads(l)['repo'] for l in open('$T')}))")
#   sbatch --array=0-$((N-1))%100 --export=ALL,TARGETS=$T scripts/narval/study_eval.sbatch
# then: python -m rg5.study.evaluate collect --targets $T --gens $RG5_WORK/study/generations \
#           --out $RG5_WORK/study/evals/$(basename $T .jsonl).jsonl
#SBATCH --account=def-daslab
#SBATCH --job-name=rg5-eval
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G   # 8G OOM-killed one repo's tests (ddrayne/openclaw-homeassistant)
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%A_%a.out

set -uo pipefail
cd "${RG5_ROOT:-$HOME/mechanistic-interpretability}"
source scripts/narval/env.sh
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
python -m rg5.study.evaluate run --root "$RG5_WORK/study" --targets "$TARGETS" \
    --gens "${GEN_OUT:-$RG5_WORK/study/generations}" --index "$SLURM_ARRAY_TASK_ID" \
    ${MODELS:+--models $MODELS}
