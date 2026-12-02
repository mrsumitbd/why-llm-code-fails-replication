#!/bin/bash
# RQ4: probe-triggered context with the gate refitted on the corrected RQ2c labels
# (rq4_detect_v2, threshold from dirs_v2/threshold.json), against within-model random
# triggers of the same rate (10,000), on test, dev and the confirmation sample; plus the
# overlap of the triggered targets with the first gate's (rq4_detect, p >= 0.47).
#SBATCH --account=def-daslab
#SBATCH --job-name=rg5-rq4-trig2
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=%x-%j.out
set -euo pipefail
cd "${RG5_ROOT:-$HOME/mechanistic-interpretability}"
source scripts/narval/env.sh
python - <<'PY'
import json, numpy as np
from pathlib import Path
from rg5.rq4.report import load_evals, load_events
from rg5.rq4.sensitivity import permutation
W=Path("/scratch/mrahman2/rg5")
thr2=json.load(open(W/"rq4/dirs_v2/threshold.json"))["threshold"]
sets={
 "test":(W/"study/evals/targets_test", W/"rq3/evals/targets_test", W/"rq4/generations",
         ("kag","kag+cag+rag","kag+rag","kag+cag","rag","cag","cag+rag","oracle")),
 "dev":(W/"study/evals/targets_dev", W/"rq3/evals/targets_dev", W/"rq4/generations",
         ("kag","kag+cag+rag","kag+rag","kag+cag","rag","cag","cag+rag","oracle")),
 "confirm":(W/"rq4/confirm/evals/targets_rq4confirm", W/"rq4/confirm/evals/targets_rq4confirm",
            W/"rq4/confirm/generations", ("kag","kag+cag+rag")),
}
out={"threshold_v2":thr2}
for split,(bdir,cdir,gdir,conds) in sets.items():
    base=load_evals([bdir]); ctx=load_evals([cdir])
    e1=load_events([gdir/"rq4_detect"]); e2=load_events([gdir/"rq4_detect_v2"])
    for cond in conds:
        keys=[(m,t) for (c,m,t) in base if c=="none" and (cond,m,t) in ctx
              and ("rq4_detect_v2",m,t) in e2 and ("rq4_detect",m,t) in e1]
        b=np.array([base[("none",m,t)]["outcome"]=="pass" for m,t in keys])
        a=np.array([ctx[(cond,m,t)]["outcome"]=="pass" for m,t in keys])
        net=(a&~b).astype(int)-(~a&b).astype(int)
        t1=np.array([any((x.get("probe") or 0)>=0.47 for x in e1[("rq4_detect",m,t)]["events"]) for m,t in keys])
        t2=np.array([any((x.get("probe") or 0)>=thr2 for x in e2[("rq4_detect_v2",m,t)]["events"]) for m,t in keys])
        models=np.array([m for m,_ in keys])
        r={"pairs":len(keys),"net_all":int(net.sum())}
        for name,tr in (("v1",t1),("v2",t2)):
            r[name]={"triggered":int(tr.sum()),"fixes":int(((a&~b)&tr).sum()),"breaks":int(((~a&b)&tr).sum()),
                     "net":int(net[tr].sum()),"p_one_sided":round(permutation(net,tr,models),4)}
        r["trigger_jaccard"]=round(float((t1&t2).sum()/max(1,(t1|t2).sum())),4)
        out[f"{split}:{cond}"]=r
        print(split,cond,json.dumps(r),flush=True)
json.dump(out,open(W/"rq4/report/trigger_v2.json","w"),indent=1)
PY
