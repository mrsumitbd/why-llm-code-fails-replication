"""RQ2c (2026-11-15, Sumit approved): is the early pass/fail signal the model's own knowledge,
or a task-difficulty representation that every code model shares?

The baselines (rg5.rq1.early baselines) showed that another model's prompt_last state
predicts a model's failures about as well as its own state, and Qwen's states predict the
other four models' failures better than their own. A shared difficulty signal predicts
that pattern. This test separates the two readings on the targets where they disagree.

For a subject model m, over targets captured (not truncated) for all five models:

- outcomes: y = m passes; k = how many of the other four models pass (0..4).
- scores (repo-grouped outer CV; layer and L2 by inner CV, as in early.baselines): m's own
  prompt_last probe, and each other model's prompt_last probe trained on m's labels.
- subsets:
    all        every target;
    split      targets where the five models do not all agree;
    against    targets where m's outcome is the opposite of at least 3 of the 4 others
               (m passes where they fail, or fails where they pass). A pure difficulty
               signal ranks these backwards (AUROC below 0.5); only model-specific
               knowledge can rank them right.
  AUROC of own and of each other model's probe on each subset, and own minus other with a
  repository bootstrap.
- oracle difficulty: stacked meta + k (the other models' actual outcomes, the best possible
  difficulty measure, not available at inference) vs meta + k + own probe. If the own state
  still adds, m's state carries something about m beyond how hard the task is.

Results are reported for test and dev separately as well as pooled (repos never cross
splits, so the grouped folds keep them apart).

    python -m rg5.rq2.shared --model qwen25-coder-7b --out $RG5_WORK/rq1/early_study \
        --targets study/targets_test.jsonl study/targets_dev.jsonl
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

MODELS = ("qwen25-coder-7b", "deepseek-coder-6.7b", "codellama-7b", "starcoder2-7b", "llama31-8b")


def subsets(y, k, n_others: int = 4) -> dict:
    """Boolean masks over targets: all, split (not unanimous), against (m opposite to at
    least 3 of the 4 others)."""
    import numpy as np

    y, k = np.asarray(y, dtype=float), np.asarray(k)
    unanimous = ((y == 1) & (k == n_others)) | ((y == 0) & (k == 0))
    against = ((y == 1) & (k <= n_others - 3)) | ((y == 0) & (k >= 3))
    return {"all": np.ones(len(y), bool), "split": ~unanimous, "against": against}


def target_splits(paths: list[Path]) -> dict[str, str]:
    """target_id -> split name ('test', 'dev') from the frozen target files."""
    out = {}
    for p in paths:
        name = "dev" if "dev" in p.name else "test"
        for ln in p.open():
            if ln.strip():
                out[json.loads(ln)["target_id"]] = name
    return out


def run(args) -> None:
    import numpy as np

    from rg5.rq1.early import (
        POSITIONS,
        auroc,
        cluster_bootstrap_diff,
        cv_auroc,
        fit_predict,
        group_folds,
        oof_scores,
    )

    p0 = POSITIONS.index("prompt_last")
    others = [m for m in MODELS if m != args.model]
    data = {}
    for m in MODELS:
        X = np.load(args.out / f"{m}_early.npy", mmap_mode="r")
        meta = [json.loads(ln) for ln in (args.out / f"{m}_early.jsonl").open()]
        data[m] = (X, {r["target_id"]: (i, r) for i, r in enumerate(meta)})
    common = sorted(
        set.intersection(
            *(
                {t for t, (_, r) in idx.items() if not r.get("truncated")}
                for _, idx in data.values()
            )
        )
    )
    _, idx_m = data[args.model]
    meta = [idx_m[t][1] for t in common]
    Y = {
        m: np.array([data[m][1][t][1]["outcome"] == "pass" for t in common], float) for m in MODELS
    }
    y = Y[args.model]
    k = sum(Y[o] for o in others)
    groups = [r["repo"] for r in meta]
    split_of = target_splits(args.targets)
    split = np.array([split_of.get(t, "unknown") for t in common])
    folds = group_folds(groups)
    M = np.array([[r["granularity"] == "class", r["n_deps"] or 0, bool(r["has_docstring"]),
                   np.log1p(r["prompt_tokens"])] for r in meta], dtype=float)  # fmt: skip
    K = np.eye(5)[k.astype(int)]  # one-hot count of other models passing
    grid = [float(v) for v in args.l2_grid.split(",")]

    def states(m):
        X, idx = data[m]
        return np.asarray(X[[idx[t][0] for t in common], p0], dtype=np.float32)  # [N, L, d]

    feats = {"own": states(args.model), **{o: states(o) for o in others}}

    def pick(F, tr, inner):
        layers = range(0, F.shape[1], args.layer_step)
        return max(((la, l2) for la in layers for l2 in grid),
                   key=lambda c: cv_auroc(F[tr, c[0]], y[tr], inner, l2=c[1]))  # fmt: skip

    s = {b: np.zeros(len(y)) for b in feats}
    s_mk, s_mko = np.zeros(len(y)), np.zeros(len(y))
    chosen = {b: [] for b in feats}
    for tr, te in folds:
        inner = group_folds([groups[i] for i in tr], seed=1)
        o_tr = None
        for b, F in feats.items():
            la, l2 = pick(F, tr, inner)
            chosen[b].append([int(la), l2])
            s[b][te] = fit_predict(F[tr, la], y[tr], F[te, la], l2=l2)
            if b == "own":
                o_tr = oof_scores(F[tr, la], y[tr], inner, l2=l2)
        s_mk[te] = fit_predict(np.c_[M[tr], K[tr]], y[tr], np.c_[M[te], K[te]])
        s_mko[te] = fit_predict(np.c_[M[tr], K[tr], o_tr], y[tr], np.c_[M[te], K[te], s["own"][te]])
        print(f"fold done: own layer/l2 {chosen['own'][-1]}", flush=True)

    def report(mask):
        g = [groups[i] for i in np.where(mask)[0]]
        ym = y[mask]
        r = {"n": int(mask.sum()), "n_pass": int(ym.sum()),
             "own_auroc": round(auroc(ym, s["own"][mask]), 4), "others": {}}  # fmt: skip
        if 0 < ym.sum() < len(ym) and len(set(g)) > 1:
            for o in others:
                r["others"][o] = {
                    "auroc": round(auroc(ym, s[o][mask]), 4),
                    "own_vs_other": cluster_bootstrap_diff(ym, s["own"][mask], s[o][mask], g),
                }
        return r

    out = {"model": args.model, "n": len(y), "chosen": chosen,
           "k_distribution": {str(i): int((k == i).sum()) for i in range(5)},
           "oracle_difficulty": {
               "meta_k_auroc": round(auroc(y, s_mk), 4),
               "meta_k_own_auroc": round(auroc(y, s_mko), 4),
               "meta_k_own_vs_meta_k": cluster_bootstrap_diff(y, s_mko, s_mk, groups)},
           "subsets": {}}  # fmt: skip
    for sp in ("pooled", "test", "dev"):
        base = np.ones(len(y), bool) if sp == "pooled" else split == sp
        if not base.any():
            continue
        out["subsets"][sp] = {
            name: report(base & mask) for name, mask in subsets(y, k).items() if (base & mask).any()
        }
    (args.out / f"{args.model}_shared.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k_: v for k_, v in out.items() if k_ != "chosen"}))


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m rg5.rq2.shared")
    p.add_argument("--model", required=True, choices=MODELS)
    p.add_argument("--out", type=Path, required=True, help="early_study dir (inputs + output)")
    p.add_argument("--targets", type=Path, nargs="+", required=True)
    p.add_argument("--layer-step", type=int, default=4)
    p.add_argument("--l2-grid", default="10,100,1000,10000")
    run(p.parse_args(argv))


if __name__ == "__main__":
    main()
