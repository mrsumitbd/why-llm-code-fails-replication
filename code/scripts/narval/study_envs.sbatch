#!/bin/bash
# Main study, compute side: per repo, install offline from the wheelhouse (compiling on the
# node, not the login node), pack venv.sqfs, run the suite with coverage contexts and extract
# candidate targets. One array task per fetched repo (rank order). Fetch first on a login node:
#   python -m rg5.data.envs bases && python -m rg5.data.envs fetch --jobs 4
# then:
#   L=$RG5_WORK/study/arrays/train_$(date +%Y%m%d%H%M).txt
#   N=$(python -m rg5.data.envs count --splits train --write $L)
#   sbatch --array=0-$((N-1))%100 --export=ALL,LIST=$L scripts/narval/study_envs.sbatch
# LIST freezes the index space at submit time (later fetches can't shift it). A rerun of a
# few repos: write their names to a file and pass it as LIST. Without LIST the index space
# is "fetched repos of SPLITS in rank order", recomputed by every step (fragile).
#SBATCH --account=def-daslab
#SBATCH --job-name=rg5-envs
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%A_%a.out

set -uo pipefail
cd "${RG5_ROOT:-$HOME/mechanistic-interpretability}"
source scripts/narval/env.sh
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
ROOT="$RG5_WORK/study"
SPLITS="${SPLITS:-test,dev}"   # sbatch --export=ALL,SPLITS=train ... for the training pool
SEL=(--splits "$SPLITS")
[ -n "${LIST:-}" ] && SEL=(--list "$LIST")
python -m rg5.data.envs build --root "$ROOT" --index "$SLURM_ARRAY_TASK_ID" "${SEL[@]}"
python -m rg5.data.envs coverage --root "$ROOT" --index "$SLURM_ARRAY_TASK_ID" "${SEL[@]}" --timeout 3600
