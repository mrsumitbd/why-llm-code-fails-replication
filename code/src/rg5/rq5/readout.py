"""RQ5 proof-of-concept readouts, shared by the three cases.

Input: an rg5.rq1.replay output directory (<model>.jsonl rows + <model>_resid.npy with the
residual stream at every layer, [N, L, d]) whose rows carry the case label in `exception`
(and a sub-kind in `error_class`). A contrast names the positive and negative labels:

    --pos rq5:invented --neg rq5:pypi --kind library      (case A)

Per model:
1. Probe: L2 logistic probe per layer with repository-grouped folds (rg5.rq1.early, as in
   RQ2c), against shuffled labels; a nested estimate (layer chosen inside each outer fold)
   compared with the token's own log-probability (lower = more suspect) by a repository
   bootstrap of the AUROC difference (2,000 resamples).
2. Where the decision is made: logit-lens (and, with --lens, tuned-lens) commitment depth (first layer from which the
   token is and stays top-1, / L; 1.0 = never), and direct logit attribution of attention
   and of MLPs summed over the last third of the layers (RQ1's late band). Positive minus
   negative mean, repository-bootstrap 95% CI.

Only the first occurrence of a module in a generation is kept (later ones copy the first).

    python -m rg5.rq5.readout --replay runs/rq5/replay_dev --pos rq5:invented \
        --neg rq5:pypi --kind library --out runs/rq5/caseA_dev.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def boot_diff(a_vals, a_groups, b_vals, b_groups, n_boot: int = 2000, seed: int = 0) -> dict:
    """mean(a) - mean(b) with a bootstrap over repositories (both groups resampled
    together, by repository)."""
    import numpy as np

    rng = np.random.default_rng(seed)
    a_vals, b_vals = np.asarray(a_vals, float), np.asarray(b_vals, float)
    a_groups, b_groups = np.asarray(a_groups), np.asarray(b_groups)
    repos = sorted(set(a_groups) | set(b_groups))
    ia = {g: np.where(a_groups == g)[0] for g in repos}
    ib = {g: np.where(b_groups == g)[0] for g in repos}
    diffs = []
    for _ in range(n_boot):
        pick = rng.choice(repos, len(repos))
        xa = np.concatenate([a_vals[ia[g]] for g in pick])
        xb = np.concatenate([b_vals[ib[g]] for g in pick])
        if len(xa) and len(xb):
            diffs.append(xa.mean() - xb.mean())
    est = a_vals.mean() - b_vals.mean()
    diffs = np.asarray(diffs)
    # two-sided bootstrap p (share of resamples on the other side of zero, doubled), for
    # multiplicity correction across models and measures (Holm)
    p_two = min(1.0, 2 * min((diffs <= 0).mean(), (diffs >= 0).mean()))
    return {"pos_mean": round(float(a_vals.mean()), 4), "neg_mean": round(float(b_vals.mean()), 4),
            "diff": round(float(est), 4),
            "ci95": [round(float(np.quantile(diffs, 0.025)), 4), round(float(np.quantile(diffs, 0.975)), 4)],
            "p_two_sided": round(float(p_two), 5), "n_boot": int(len(diffs))}


def model_readout(rows, X, pos, neg, kind, min_pos, layer_step, where_only: bool = False,
                  n_boot: int = 2000) -> dict:
    import numpy as np

    from rg5.rq1.early import auroc, cluster_bootstrap_diff, cv_auroc, fit_predict, group_folds

    seen, keep = set(), []
    for i in sorted(range(len(rows)), key=lambda i: (rows[i]["gen_key"], rows[i]["token_index"])):
        r = rows[i]
        if r["exception"] not in (pos, neg) or (kind and r.get("error_class") not in kind):
            continue
        # imports: first occurrence of a module per generation; other cases: per position
        k = (r["gen_key"], r["token_text"]) if r.get("track") == "rq5_import" else (r["gen_key"], r.get("part"), r["token_index"])
        if k not in seen:
            seen.add(k)
            keep.append(i)
    rows = [rows[i] for i in keep]
    y = np.array([r["exception"] == pos for r in rows], dtype=float)
    groups = [r["repo"] for r in rows]
    L = len(rows[0]["dla_attn"]) if rows else 0
    out = {"n": len(y), "n_pos": int(y.sum()), "n_repos": len(set(groups)),
           "n_repos_with_pos": len({g for g, t in zip(groups, y) if t}),
           "replay_agrees": round(float(np.mean([r["replay_agrees"] for r in rows])), 4) if rows else None}
    if not rows or y.sum() == 0 or y.sum() == len(y):
        return out
    lp = np.array([r["final_logprob"] for r in rows])
    out["logprob_auroc"] = round(auroc(y, -lp), 4)
    late = range(L - L // 3, L)
    feats = {
        "commit_depth": [(r["first_top1_layer"] if r["first_top1_layer"] is not None else L) / L for r in rows],
        **({"commit_depth_tuned": [(r["tuned_first_top1_layer"] if r["tuned_first_top1_layer"] is not None else L) / L
                                   for r in rows]} if "tuned_first_top1_layer" in rows[0] else {}),
        "attn_late": [sum(r["dla_attn"][i] for i in late) for r in rows],
        "mlp_late": [sum(r["dla_mlp"][i] for i in late) for r in rows],
        "final_logprob": list(lp),
    }
    gp = [g for g, t in zip(groups, y) if t]
    gn = [g for g, t in zip(groups, y) if not t]
    out["where"] = {name: boot_diff([v for v, t in zip(vals, y) if t], gp, [v for v, t in zip(vals, y) if not t], gn,
                                    n_boot=n_boot)
                    for name, vals in feats.items()}  # fmt: skip
    if where_only:
        return out
    if y.sum() < min_pos or len(set(gp)) < 5:
        out["probe"] = f"skipped: {int(y.sum())} positives in {len(set(gp))} repositories (need {min_pos} in 5)"
        return out
    Xk = X[keep]
    folds = group_folds(groups)
    layers = list(range(0, Xk.shape[1], layer_step))
    out["per_layer"] = {la: {"auroc": round(cv_auroc(np.asarray(Xk[:, la], np.float32), y, folds), 4),
                             "shuffled": round(cv_auroc(np.asarray(Xk[:, la], np.float32), y, folds, shuffle_seed=0), 4)}
                        for la in layers}  # fmt: skip
    s_probe, chosen = np.zeros(len(y)), []
    for tr, te in folds:
        inner = group_folds([groups[i] for i in tr], seed=1)
        best = max(layers, key=lambda la: cv_auroc(np.asarray(Xk[tr, la], np.float32), y[tr], inner))
        chosen.append(int(best))
        Xb = np.asarray(Xk[:, best], np.float32)
        s_probe[te] = fit_predict(Xb[tr], y[tr], Xb[te])
    out["probe_auroc_nested"] = round(auroc(y, s_probe), 4)
    out["layers_chosen"] = chosen
    out["probe_vs_logprob"] = cluster_bootstrap_diff(y, s_probe, -lp, groups)
    return out


def main(argv: list[str] | None = None) -> None:
    import numpy as np

    p = argparse.ArgumentParser(prog="python -m rg5.rq5.readout")
    p.add_argument("--replay", type=Path, required=True)
    p.add_argument("--pos", required=True)
    p.add_argument("--neg", required=True)
    p.add_argument("--kind", nargs="*", default=[], help="keep rows with these error_class values")
    p.add_argument("--min-pos", type=int, default=20)
    p.add_argument("--layer-step", type=int, default=2)
    p.add_argument("--cases", type=Path, required=True, help="the cases file the replay read")
    p.add_argument("--lens", type=Path, help="rg5.rq2.lens apply output for this replay (tuned lens)")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--where-only", action="store_true",
                   help="only the attribution/commitment readouts (no probes; no states needed)")
    p.add_argument("--n-boot", type=int, default=2000)
    a = p.parse_args(argv)
    cases = [json.loads(ln) for ln in a.cases.open()]
    res = {"contrast": {"pos": a.pos, "neg": a.neg, "kind": a.kind}, "models": {}}
    for jl in sorted(a.replay.glob("*.jsonl")):
        rows = [json.loads(ln) for ln in jl.open()]
        # the replay numbers cases within its model, in file order (rg5.rq1.replay)
        mine = [c for c in cases if c["model"] == jl.stem]
        tuned = {}
        if a.lens and (a.lens / jl.name).exists():
            tuned = {(t["case"], t["role"]): t["tuned_first_top1_layer"] for t in map(json.loads, (a.lens / jl.name).open())}
        for r in rows:
            r["repo"] = mine[r["case"]]["repo"]
            if tuned:
                r["tuned_first_top1_layer"] = tuned.get((r["case"], r["role"]))
        X = None if a.where_only else np.load(jl.with_name(jl.stem + "_resid.npy"), mmap_mode="r")
        res["models"][jl.stem] = model_readout(rows, X, a.pos, a.neg, a.kind, a.min_pos, a.layer_step,
                                               where_only=a.where_only, n_boot=a.n_boot)
        print(jl.stem, json.dumps({k: v for k, v in res["models"][jl.stem].items() if k != "per_layer"}), flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
