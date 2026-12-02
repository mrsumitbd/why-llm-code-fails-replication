#!/encs/bin/bash
#SBATCH --job-name=rg5-rq5-stackdl
#SBATCH -A eshihab
#SBATCH -p ps
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=04:00:00
#SBATCH --output=/speed-scratch/m_ahma/rg5/logs/%x-%j.out
# RQ5 case B: The Stack (dedup) Python parquet files, as a Slurm job (never on speed-submit).
D=/speed-scratch/m_ahma/rg5/rq5/stack_python
H=/speed-scratch/m_ahma/rg5/rq5/.hfh
cd $D || exit 1
curl -sfI https://huggingface.co > /dev/null || { echo "no internet on $(hostname)"; rm -f $H; exit 2; }
for i in $(seq -f "%05g" 0 143); do
  f=data-$i-of-00144.parquet
  [ -s $f ] && continue
  curl -sfL --retry 5 -H @$H -o $f.part "https://huggingface.co/datasets/bigcode/the-stack-dedup/resolve/main/data/python/$f" && mv $f.part $f || echo "fail $f"
done
rm -f $H
echo done $(ls *.parquet | wc -l)
