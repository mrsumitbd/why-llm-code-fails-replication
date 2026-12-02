#!/bin/bash
# RQ1 sensitivity to memorised targets (rg5.rq1.sensitivity), CPU only. One split per
# submission: point estimates, a repo-cluster bootstrap array (100 tasks x REPS), combine.
#   D=$RG5_WORK/rq1/sensitivity/test
#   common="SPLIT=test TOKENS=$D/tokens.csv OUTCOMES=$D/outcomes.csv EXCLUDE=$SCRATCH/rg5/rq5/memorised_targets.json OUT=$D"
#   p=$(env $common MODE=point sbatch --parsable --export=ALL scripts/narval/rq1_sensitivity.sbatch)
#   b=$(env $common MODE=boot sbatch --parsable --export=ALL --array=0-99 scripts/narval/rq1_sensitivity.sbatch)
#   env $common MODE=combine sbatch --export=ALL --dependency=afterok:$p:$b scripts/narval/rq1_sensitivity.sbatch
#SBATCH --account=def-daslab
#SBATCH --job-name=rg5-rq1-sens
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=03:00:00
#SBATCH --output=%x-%A_%a.out

set -euo pipefail
cd "${RG5_ROOT:-$HOME/mechanistic-interpretability}"
source scripts/narval/env.sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
IN=(--tokens "$TOKENS" --outcomes "$OUTCOMES" --exclude "$EXCLUDE" --split "$SPLIT")
case "$MODE" in
  point)   python -m rg5.rq1.sensitivity point "${IN[@]}" --out "$OUT" ;;
  boot)    python -m rg5.rq1.sensitivity boot "${IN[@]}" --out "$OUT" \
               --task "$SLURM_ARRAY_TASK_ID" --reps "${REPS:-10}" ;;
  combine) python -m rg5.rq1.sensitivity combine --split "$SPLIT" --out "$OUT" ;;
esac
