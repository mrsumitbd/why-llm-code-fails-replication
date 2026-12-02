"""Does a non-linear probe read more than the linear attribute-exists probe of RQ2c?

The RQ2c probe is linear because the claim is that the model represents the property in a
form its own later layers (and a steering edit) can use, and because a more expressive
probe can learn the task itself rather than read it (Hewitt and Liang, 2019). This module
checks whether that choice hides information: on the same reads, folds and layers as the
linear probe (the layers it chose in each outer fold, from <model>_attr_probe.json), it
fits a one-hidden-layer MLP probe and reports

* nested AUROC of the MLP probe and of the linear probe, and their difference with a
  repository bootstrap (2,000 resamples);
* selectivity (Hewitt and Liang): AUROC on true labels minus AUROC on shuffled labels,
  for both probes.

If the MLP gains nothing over the linear probe, the property is linearly decodable and the
linear probe is the right model for it.

    python -m rg5.rq2.nonlinear --model llama31-8b --attr $RG5_WORK/rq2/attrprobe_v2
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def select(meta: list[dict]) -> list[int]:
    """First occurrence of each attribute name per generation (as in rg5.rq1.attrprobe)."""
    order = sorted(range(len(meta)), key=lambda i: (meta[i]["gen_key"], meta[i]["token_index"]))
    seen, keep = set(), []
    for i in order:
        k = (meta[i]["gen_key"], meta[i]["attr"])
        if k not in seen:
            seen.add(k)
            keep.append(i)
    return sorted(keep)


def mlp_fit_predict(Xtr, ytr, Xte, hidden: int = 256, wd: float = 1e-2, epochs: int = 300,
                    seed: int = 0):
    """One hidden layer (ReLU, dropout 0.2), AdamW, full batch, standardised inputs;
    the number of epochs is chosen on a held-out 20% of the training repositories' reads."""
    import numpy as np
    import torch

    torch.manual_seed(seed)
    Xtr = torch.as_tensor(np.asarray(Xtr), dtype=torch.float32)
    Xte = torch.as_tensor(np.asarray(Xte), dtype=torch.float32)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
    y = torch.as_tensor(np.asarray(ytr), dtype=torch.float32)
    n = len(y)
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(seed))
    va, tr = perm[: n // 5], perm[n // 5:]

    def make():
        return torch.nn.Sequential(torch.nn.Dropout(0.2), torch.nn.Linear(Xtr.shape[1], hidden),
                                   torch.nn.ReLU(), torch.nn.Dropout(0.2),
                                   torch.nn.Linear(hidden, 1))  # fmt: skip

    def train(idx, n_epochs, track=None):
        torch.manual_seed(seed)
        net = make()
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=wd)
        pos = y[idx].mean().clamp(1e-3, 1 - 1e-3)
        lossf = torch.nn.BCEWithLogitsLoss(pos_weight=(1 - pos) / pos)
        best = (-1.0, 0)
        for ep in range(1, n_epochs + 1):
            net.train()
            opt.zero_grad()
            loss = lossf(net(Xtr[idx]).squeeze(-1), y[idx])
            loss.backward()
            opt.step()
            if track is not None and ep % 10 == 0:
                from rg5.rq1.early import auroc

                net.eval()
                with torch.no_grad():
                    a = auroc(y[track].numpy(), net(Xtr[track]).squeeze(-1).numpy())
                if a == a and a > best[0]:
                    best = (a, ep)
        return net, best[1] or n_epochs

    _, best_ep = train(tr, epochs, track=va)
    net, _ = train(torch.arange(n), best_ep)
    net.eval()
    with torch.no_grad():
        return net(Xte).squeeze(-1).numpy()


def run(args) -> dict:
    import numpy as np

    from rg5.rq1.early import auroc, cluster_bootstrap_diff, fit_predict, group_folds

    X = np.load(args.attr / f"{args.model}_attr.npy", mmap_mode="r")
    meta = [json.loads(ln) for ln in (args.attr / f"{args.model}_attr.jsonl").open()]
    keep = select(meta)
    meta = [meta[i] for i in keep]
    y = np.array([m["label"] == 0 for m in meta], dtype=float)
    groups = [m["repo"] for m in meta]
    folds = group_folds(groups)
    chosen = json.loads((args.attr / f"{args.model}_attr_probe.json").read_text())["layers_chosen"]
    rng = np.random.default_rng(0)
    idx = np.asarray(keep)
    cache: dict = {}
    s_lin, s_mlp = np.zeros(len(y)), np.zeros(len(y))
    s_lin_sh, s_mlp_sh = np.zeros(len(y)), np.zeros(len(y))
    for (tr, te), la in zip(folds, chosen):
        if la not in cache:
            cache[la] = np.asarray(X[idx, la], dtype=np.float32)
        Xl = cache[la]
        ytr_sh = y[tr].copy()
        rng.shuffle(ytr_sh)
        s_lin[te] = fit_predict(Xl[tr], y[tr], Xl[te])
        s_mlp[te] = mlp_fit_predict(Xl[tr], y[tr], Xl[te])
        s_lin_sh[te] = fit_predict(Xl[tr], ytr_sh, Xl[te])
        s_mlp_sh[te] = mlp_fit_predict(Xl[tr], ytr_sh, Xl[te])
    out = {
        "model": args.model, "n": len(y), "n_missing": int(y.sum()), "layers": chosen,
        "linear_auroc": round(auroc(y, s_lin), 4), "mlp_auroc": round(auroc(y, s_mlp), 4),
        "mlp_minus_linear": cluster_bootstrap_diff(y, s_mlp, s_lin, groups),
        "linear_shuffled_auroc": round(auroc(y, s_lin_sh), 4),
        "mlp_shuffled_auroc": round(auroc(y, s_mlp_sh), 4),
    }
    out["linear_selectivity"] = round(out["linear_auroc"] - out["linear_shuffled_auroc"], 4)
    out["mlp_selectivity"] = round(out["mlp_auroc"] - out["mlp_shuffled_auroc"], 4)
    return out


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m rg5.rq2.nonlinear")
    p.add_argument("--model", required=True)
    p.add_argument("--attr", type=Path, required=True, help="attrprobe dir (states + labels)")
    p.add_argument("--out", type=Path, help="default: <attr>/<model>_attr_nonlinear.json")
    a = p.parse_args(argv)
    res = run(a)
    (a.out or a.attr / f"{a.model}_attr_nonlinear.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res))


if __name__ == "__main__":
    main()
