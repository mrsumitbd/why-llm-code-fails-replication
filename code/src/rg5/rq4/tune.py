"""RQ4a: choose the gate threshold and push strength on dev, offline (CPU).

Every labelled attribute read of the RQ2c probe (rg5.rq1.attrprobe capture) gets its
held-out probe score z = (h.d - mu) / gap at the probe layer, with the direction of the
fold that does not contain its repository (rg5.rq2.ablate directions). For each threshold
we report how often the gate fires on missing and on existing reads, and, for the reads
that rg5.rq2.ablate edited, what a push of strength alpha toward "exists" does when the
gate fires: the share of missing reads whose name changes, and the share of existing
reads whose name changes (damage). Only dev reads are used to choose; test is reported
for information only and must not be used to choose.

    python -m rg5.rq4.tune --model qwen25-coder-7b --attr $RG5_WORK/rq2/attrprobe \
        --dirs $RG5_WORK/rq2/ablate_v3 --targets study/targets_test.jsonl \
        study/targets_dev.jsonl --out $RG5_WORK/rq4/tune
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

THRESHOLDS = (-1.0, -0.5, -0.25, 0.0, 0.25, 0.5, 1.0)
PROBE_P = (0.05, 0.1, 0.2, 0.3, 0.5, 0.7)


def fit_probe(H, y, fold_of, l2: float):
    """Cross-fitted L2 logistic probe on the same folds as the directions, folded into raw
    space: logit = h @ W[f] + B[f]. Returns W [k, d], B [k] and held-out logits."""
    import numpy as np
    import torch

    k = int(fold_of.max()) + 1
    W, B, out = [], [], np.zeros(len(y))
    for f in range(k):
        tr, te = fold_of != f, fold_of == f
        Xtr = torch.as_tensor(H[tr])
        mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
        Z = (Xtr - mu) / sd
        yt = torch.as_tensor(y[tr], dtype=torch.float32)
        w = torch.zeros(Z.shape[1], requires_grad=True)
        b = torch.zeros(1, requires_grad=True)
        opt = torch.optim.LBFGS([w, b], max_iter=200, line_search_fn="strong_wolfe")

        def closure(Z=Z, yt=yt, w=w, b=b, opt=opt):
            opt.zero_grad()
            loss = torch.nn.functional.binary_cross_entropy_with_logits(Z @ w + b, yt) \
                + l2 * (w @ w) / len(yt)
            loss.backward()
            return loss

        opt.step(closure)
        with torch.no_grad():
            we = (w / sd).numpy()
            be = float(b - (mu * w / sd).sum())
        W.append(we)
        B.append(be)
        out[te] = H[te] @ we + be
    return np.array(W), np.array(B), out


def run(args) -> None:
    import numpy as np

    from rg5.rq2.shared import target_splits

    z = np.load(args.dirs / f"{args.model}_directions.npz")
    layer, index, fold_of = int(z["layer"]), z["index"], z["fold_of"]
    X = np.load(args.attr / f"{args.model}_attr.npy", mmap_mode="r")
    meta = [json.loads(ln) for ln in (args.attr / f"{args.model}_attr.jsonl").open()]
    split_of = target_splits(args.targets)
    H = np.asarray(X[index, layer], dtype=np.float32)
    f = fold_of
    score = ((H * z["D"][f]).sum(1) - z["mu"][f]) / z["gap"][f]
    rows = [meta[int(i)] for i in index]
    miss = np.array([r["label"] == 0 for r in rows])
    from rg5.rq1.early import auroc

    args.out.mkdir(parents=True, exist_ok=True)
    W, B, logit = fit_probe(H, miss.astype(float), f, args.l2)
    np.savez(args.dirs / f"{args.model}_probe.npz", W=W, B=B, layer=layer)
    prob = 1 / (1 + np.exp(-logit))
    # per-read held-out scores, for choosing the gate threshold by a stated criterion
    np.savez(args.out / f"{args.model}_scores.npz", prob=prob, z=score, missing=miss,
             split=np.array([split_of.get(meta[int(i)]["target_id"], "?") for i in index]),
             repo=np.array([meta[int(i)]["repo"] for i in index]))
    split = np.array([split_of.get(r["target_id"], "?") for r in rows])
    key = {(r["gen_key"], r["token_index"], r["attr"]): k for k, r in enumerate(rows)}

    edits: dict = {}
    abl = args.dirs / f"{args.model}.jsonl"
    if abl.exists():
        for ln in abl.open():
            e = json.loads(ln)
            k = key.get((e["gen_key"], e["token_index"], e["attr"]))
            if k is not None:
                edits[k] = e

    out: dict = {"model": args.model, "layer": layer, "splits": {},
                 "auroc": {"projection": round(auroc(miss, score), 4),
                           "probe": round(auroc(miss, logit), 4)}}  # fmt: skip
    gates = [("z", t, score > t) for t in args.thresholds]
    gates += [("p", t, prob > t) for t in PROBE_P]
    for sp in ("dev", "test"):
        mk = split == sp
        if not mk.any():
            continue
        res = {"n_missing": int((mk & miss).sum()), "n_existing": int((mk & ~miss).sum()),
               "thresholds": {}}  # fmt: skip
        for g, t, fire in gates:
            blk = {"fire_missing": round(float(fire[mk & miss].mean()), 4),
                   "fire_existing": round(float(fire[mk & ~miss].mean()), 4),
                   "alphas": {}}  # fmt: skip
            ed = [k for k in edits if mk[k] and fire[k]]
            names = sorted({n for k in ed for n in edits[k]["effects"] if n.startswith("to_existing@")})
            for n in names:
                a = n.split("@")[1]
                cm = [not edits[k]["effects"][n]["top1"] for k in ed if miss[k] and edits[k]["base_top1"]]
                ce = [not edits[k]["effects"][n]["top1"] for k in ed if not miss[k] and edits[k]["base_top1"]]
                blk["alphas"][a] = {
                    "missing_changed": round(sum(cm) / len(cm), 4) if cm else None, "n_missing": len(cm),
                    "existing_changed": round(sum(ce) / len(ce), 4) if ce else None, "n_existing": len(ce),
                }  # fmt: skip
            n_fire = int(fire[mk].sum())
            blk["precision"] = round(float(fire[mk & miss].sum()) / n_fire, 4) if n_fire else None
            res["thresholds"][f"{g}>{t}"] = blk
        out["splits"][sp] = res
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"{args.model}_tune.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out)[:3000])


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m rg5.rq4.tune")
    p.add_argument("--model", required=True)
    p.add_argument("--attr", type=Path, required=True)
    p.add_argument("--dirs", type=Path, required=True, help="rg5.rq2.ablate output dir")
    p.add_argument("--targets", type=Path, nargs="+", required=True)
    p.add_argument("--thresholds", type=float, nargs="+", default=list(THRESHOLDS))
    p.add_argument("--l2", type=float, default=10.0)
    p.add_argument("--out", type=Path, required=True)
    run(p.parse_args(argv))


if __name__ == "__main__":
    main()
