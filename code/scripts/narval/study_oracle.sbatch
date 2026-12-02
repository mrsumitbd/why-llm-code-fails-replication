#!/bin/bash
# Main study oracle: ground truth must pass its covering tests in the offline environment.
# One task per repo of the targets file:
#   T=study/targets_test.jsonl; N=$(python -c "import json;print(len({json.loads(l)['repo'] for l in open('$T')}))")
#   sbatch --array=0-$((N-1))%100 --export=ALL,TARGETS=$T scripts/narval/study_oracle.sbatch
# then: python -m rg5.data.oracle collect --targets $T --out study/oracle_test
#SBATCH --account=def-daslab
#SBATCH --job-name=rg5-oracle
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%A_%a.out

set -uo pipefail
cd "${RG5_ROOT:-$HOME/mechanistic-interpretability}"
source scripts/narval/env.sh
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
python -m rg5.data.oracle run --root "$RG5_WORK/study" --targets "$TARGETS" --index "$SLURM_ARRAY_TASK_ID"
