#!/bin/bash
#SBATCH --account=def-daslab
#SBATCH --array=0-2
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:30:00
#SBATCH --job-name=rg5-smoke
#SBATCH --output=%x-%A_%a.out
R=$SCRATCH/rg5-smoke
names=(textual-diff-view smevals visura-api)
n=${names[$SLURM_ARRAY_TASK_ID]}
module load apptainer/1.4.5
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
echo "node=$(hostname) repo=$n"
t0=$(date +%s)
cd $R/$n/repo
apptainer exec --cleanenv --containall -B $R --pwd $R/$n/repo --env HOME=/tmp,PYTHONDONTWRITEBYTECODE=1 $R/base.sif \
  $R/$n/venv/bin/python -m pytest -q -p no:cacheprovider > $R/$n/pytest.log 2>&1
rc=$?
echo "repo=$n exit=$rc runtime=$(( $(date +%s)-t0 ))s summary=$(tail -1 $R/$n/pytest.log)"
if [ $n = visura-api ]; then
  apptainer exec --cleanenv --containall -B $R -B $R/$n/venv.sqfs:/opt/venv:image-src=/ --pwd $R/$n/repo --env HOME=/tmp $R/base.sif \
    /opt/venv/bin/python -m pytest -q -p no:cacheprovider 2>&1 | tail -1 | sed 's/^/sqfs-run: /'
fi
