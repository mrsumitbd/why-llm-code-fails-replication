#!/bin/bash
# RQ4: refit the gate on the corrected RQ2c labels (attrprobe_v2): cross-fitted directions
# (rg5.rq2.ablate directions), repo->fold map, logistic probe and per-read scores
# (rg5.rq4.tune), then the F1-max threshold on pooled dev (same rule as the first gate).
#SBATCH --account=def-daslab
#SBATCH --job-name=rg5-rq4-gate2
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=%x-%j.out
set -euo pipefail
cd "${RG5_ROOT:-$HOME/mechanistic-interpretability}"
source scripts/narval/env.sh
A=$RG5_WORK/rq2/attrprobe_v2; D=$RG5_WORK/rq4/dirs_v2; mkdir -p $D
for m in qwen25-coder-7b deepseek-coder-6.7b codellama-7b starcoder2-7b llama31-8b; do
  L=$(python -c "import numpy as np;print(int(np.load('$RG5_WORK/rq4/dirs/${m}_directions.npz')['layer']))")
  python -m rg5.rq2.ablate directions --model $m --attr $A --out $D --layer $L
  python -m rg5.rq4.steer folds --model $m --attr $A --dirs $D
  python -m rg5.rq4.tune --model $m --attr $A --dirs $D --targets study/targets_test.jsonl study/targets_dev.jsonl --out $RG5_WORK/rq4/tune_v2 > /dev/null
done
python - <<'PY'
import numpy as np, glob, json
P,M,S=[],[],[]
for f in sorted(glob.glob("/scratch/mrahman2/rg5/rq4/tune_v2/*_scores.npz")):
    z=np.load(f); P.append(z["prob"]); M.append(z["missing"].astype(bool)); S.append(z["split"])
p,m,s=np.concatenate(P),np.concatenate(M),np.concatenate(S)
k=s=="dev"; pp,mm=p[k],m[k]; best=(-1,None)
for t in np.unique(np.round(pp,3)):
    f=pp>=t; tp=(f&mm).sum(); prec=tp/max(1,f.sum()); rec=tp/max(1,mm.sum())
    f1=2*prec*rec/max(1e-9,prec+rec)
    if f1>best[0]: best=(f1,float(t),float(prec),float(rec),float(f.mean()))
print(json.dumps({"dev_missing":int(mm.sum()),"f1":best[0],"threshold":best[1],"precision":best[2],"recall":best[3],"fire_rate":best[4]}))
json.dump({"threshold":best[1],"f1":best[0],"precision":best[2],"recall":best[3]},open("/scratch/mrahman2/rg5/rq4/dirs_v2/threshold.json","w"))
PY
