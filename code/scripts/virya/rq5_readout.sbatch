#!/bin/bash
# RQ5 readouts (CPU): probe + where the decision is made, from a replay directory.
#   REPLAY=$HOME/rg5/rq5/replay_dev OUT=$HOME/rg5/rq5/caseA_dev.json ARGS="--pos rq5:invented --neg rq5:pypi" \
#     sbatch scripts/virya/rq5_readout.sbatch
#SBATCH --job-name=rg5-rq5-readout
#SBATCH --partition=migs
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:25:00
#SBATCH --output=%x-%j.out
set -euo pipefail
cd "${RG5_ROOT:-$HOME/mechanistic-interpretability}"
source scripts/virya/env.sh
: "${REPLAY:?}" "${OUT:?}" "${ARGS:?}"
python -m rg5.rq5.readout --replay "$REPLAY" --out "$OUT" $ARGS
