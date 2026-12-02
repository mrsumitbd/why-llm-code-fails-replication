#!/encs/bin/bash
#SBATCH --job-name=rg5-rq5-setup
#SBATCH -A eshihab
#SBATCH -p ps
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=/speed-scratch/m_ahma/rg5/logs/%x-%j.out
# RQ5 case B scan environment on /speed-scratch (never on speed-submit).
set -e
R=/speed-scratch/m_ahma/rg5/rq5
export PIP_CACHE_DIR=/speed-scratch/m_ahma/.cache/pip TMPDIR=/speed-scratch/m_ahma/tmp
mkdir -p $PIP_CACHE_DIR $TMPDIR
/encs/pkg/python-3.11.5/root/bin/python3 -m venv $R/venv
$R/venv/bin/pip install -q numpy pyarrow tokenizers
curl -sfL -o $R/tokenizer.json https://huggingface.co/bigcode/starcoder2-7b/resolve/bb9afde76d7945da5745592525db122d4d729eb1/tokenizer.json
$R/venv/bin/python -c "import numpy,pyarrow,tokenizers;t=tokenizers.Tokenizer.from_file('$R/tokenizer.json');print('ok',len(t.encode('def f(): pass').ids))"
