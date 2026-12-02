#!/encs/bin/bash
#SBATCH --job-name=rg5-rq5-scan
#SBATCH -A eshihab
#SBATCH -p ps
#SBATCH --array=0-143%48
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH --output=/speed-scratch/m_ahma/rg5/logs/%x-%A_%a.out
# RQ5 case B: one task per The Stack Python parquet file (rg5.rq5.memo scan).
R=/speed-scratch/m_ahma/rg5/rq5
i=$(printf "%05d" $SLURM_ARRAY_TASK_ID)
export PYTHONPATH=$R/code RAYON_NUM_THREADS=4
$R/venv/bin/python -m rg5.rq5.memo scan --queries $R/memo_queries.npz --tokenizer $R/tokenizer.json \
    --parquet $R/stack_python/data-$i-of-00144.parquet --out $R/memo_hits/$i.json
