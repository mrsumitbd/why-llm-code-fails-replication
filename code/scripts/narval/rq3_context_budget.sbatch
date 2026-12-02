#!/bin/bash
# RQ3 review check: rebuild the test-split context segments at another budget (characters per
# segment; the study uses 8,000) for the same-token sensitivity run (rg5.rq3.context, CPU).
#   sbatch --array=0-1 scripts/narval/rq3_context_budget.sbatch      # 4,000 and 16,000
# then, per budget B, the same-token test on the main conditions:
#   CONTEXTS=$RG5_WORK/rq3/contexts_test_b$B.jsonl TAG=_b$B SPLIT=test \
#     CONDS=none,rag,cag,kag,kag+cag+rag,noise1,noise3 sbatch ... scripts/narval/rq3_sametoken.sbatch
#SBATCH --account=def-daslab
#SBATCH --job-name=rg5-rq3-budget
#SBATCH --array=0-1
#SBATCH --cpus-per-task=2
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=%x-%A_%a.out
set -euo pipefail
cd "${RG5_ROOT:-$HOME/mechanistic-interpretability}"
source scripts/narval/env.sh
BUDGETS=(4000 16000)
B="${BUDGET:-${BUDGETS[$SLURM_ARRAY_TASK_ID]}}"
python -m rg5.rq3.context build --targets study/targets_test.jsonl --src "$RG5_WORK/study/src" \
    --budget "$B" --out "$RG5_WORK/rq3/contexts_test_b$B.jsonl"
