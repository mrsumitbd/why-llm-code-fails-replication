"""RQ1 statistics on the replay outputs: error token vs its matched control, per model and
error class.

Design (accepted 2026-11-11): each error token is paired with its control, so the unit is
the within-pair difference d = error - control. Several pairs come from the same
repository (and some from the same generation), so d is modelled with a random intercept
per repository (statsmodels MixedLM, d ~ 1 + (1 | repo)); the fixed intercept is the
effect. Per-layer metrics give one test per layer x model x class, corrected with
Benjamini-Hochberg across that whole family. A sensitivity run drops pairs where the replay
did not reproduce the generated token (error or control), i.e. near-ties.

Metrics: final log-probability of the generated token, the layer where it becomes and stays
the top-1 prediction (logit lens; never = number of layers), and per layer the logit-lens
log-probability and the direct logit attribution of attention and MLP outputs.

    python -m rg5.rq1.stats --replay runs/rq1/replay --cases pilot/rq1/cases.jsonl \
        --out runs/rq1/stats
"""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path


def pairs(replay_rows: list[dict], cases: list[dict]) -> list[dict]:
    """Join error and control rows of each case; add repo/track/class from the case file."""
    by_case: dict[int, dict] = {}
    for r in replay_rows:
        by_case.setdefault(r["case"], {})[r["role"]] = r
    out = []
    for n, roles in by_case.items():
        if "error" in roles and "control" in roles:
            c = cases[n]
            out.append({"case": n, "repo": c["repo"], "track": c.get("track", "token"),
                        "error_class": c.get("error_class") or "name",
                        "error": roles["error"], "control": roles["control"]})  # fmt: skip
    return out


def mixed_intercept(d: list[float], repos: list[str]) -> dict:
    """Mean difference and its p-value with a repository random intercept; falls back to a
    one-sample t-test when every repo has one pair or the mixed model does not converge."""
    import numpy as np
    from scipy import stats

    d = np.asarray(d, dtype=float)
    res = {"n": len(d), "mean_diff": float(d.mean()) if len(d) else float("nan")}
    if len(d) < 5 or np.allclose(d, d[0]):
        return {**res, "estimate": res["mean_diff"], "p": float("nan"), "method": "too_few"}
    if len(set(repos)) < len(repos):
        try:
            import pandas as pd
            import statsmodels.formula.api as smf

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fit = smf.mixedlm("d ~ 1", pd.DataFrame({"d": d, "repo": repos}),
                                  groups="repo").fit(reml=True)  # fmt: skip
            if fit.converged:
                return {**res, "estimate": float(fit.params["Intercept"]),
                        "p": float(fit.pvalues["Intercept"]), "method": "mixedlm"}  # fmt: skip
        except Exception as err:  # noqa: BLE001 - singular fits etc.: fall back below
            res["mixedlm_error"] = type(err).__name__
    t = stats.ttest_1samp(d, 0.0)
    return {**res, "estimate": res["mean_diff"], "p": float(t.pvalue), "method": "t_test"}


def bh(pvals: list[float]) -> list[float]:
    """Benjamini-Hochberg adjusted p-values (NaN stays NaN)."""
    import numpy as np

    p = np.asarray(pvals, dtype=float)
    ok = ~np.isnan(p)
    q = np.full_like(p, np.nan)
    if ok.any():
        ps = p[ok]
        order = ps.argsort()
        ranked = ps[order] * len(ps) / (np.arange(len(ps)) + 1)
        ranked = np.minimum.accumulate(ranked[::-1])[::-1]
        adj = np.empty_like(ps)
        adj[order] = np.minimum(ranked, 1.0)
        q[ok] = adj
    return q.tolist()


def scalar(r: dict, metric: str, n_layers: int) -> float:
    if metric == "first_top1_layer":
        return float(n_layers if r[metric] is None else r[metric])
    return float(r[metric])


def analyse(model: str, prs: list[dict], sensitivity: bool) -> list[dict]:
    if sensitivity:
        prs = [p for p in prs if p["error"]["replay_agrees"] and p["control"]["replay_agrees"]]
    out = []
    groups = sorted({(p["track"], p["error_class"]) for p in prs})
    for track, cls in groups + [("token", "all_token")]:
        sel = [
            p
            for p in prs
            if p["track"] == track and (cls == "all_token" or p["error_class"] == cls)
        ]
        if not sel:
            continue
        L = len(sel[0]["error"]["lens_logprob"])
        repos = [p["repo"] for p in sel]
        for metric in ("final_logprob", "first_top1_layer"):
            d = [scalar(p["error"], metric, L) - scalar(p["control"], metric, L) for p in sel]
            out.append({"model": model, "track": track, "class": cls, "metric": metric,
                        "layer": None, **mixed_intercept(d, repos)})  # fmt: skip
        for metric in ("lens_logprob", "dla_attn", "dla_mlp"):
            for layer in range(L):
                d = [p["error"][metric][layer] - p["control"][metric][layer] for p in sel]
                out.append({"model": model, "track": track, "class": cls, "metric": metric,
                            "layer": layer, **mixed_intercept(d, repos)})  # fmt: skip
    return out


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m rg5.rq1.stats")
    p.add_argument("--replay", type=Path, required=True, help="dir with <model>.jsonl")
    p.add_argument("--cases", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("runs/rq1/stats"))
    args = p.parse_args(argv)

    cases_all = [json.loads(ln) for ln in args.cases.open()]
    results = []
    for f in sorted(args.replay.glob("*.jsonl")):
        model = f.stem
        cases = [c for c in cases_all if c["model"] == model]  # replay's case index
        rows = [json.loads(ln) for ln in f.open()]
        prs = pairs(rows, cases)
        for sens in (False, True):
            for r in analyse(model, prs, sens):
                results.append({**r, "sensitivity_drop_disagree": sens})
    # one correction family per (analysis, per-layer vs scalar)
    for sens in (False, True):
        for per_layer in (False, True):
            fam = [r for r in results if r["sensitivity_drop_disagree"] == sens
                   and (r["layer"] is not None) == per_layer]  # fmt: skip
            for r, q in zip(fam, bh([r["p"] for r in fam])):
                r["q_bh"] = q
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "rq1_stats.jsonl").open("w") as fh:
        for r in results:
            fh.write(json.dumps(r) + "\n")
    scal = [r for r in results if r["layer"] is None and not r["sensitivity_drop_disagree"]]
    for r in scal:
        print(f"{r['model']:20s} {r['track']:10s} {r['class']:10s} {r['metric']:16s} "
              f"n={r['n']:4d} diff={r['estimate']:+.3f} q={r.get('q_bh', float('nan')):.3g} "
              f"({r['method']})")  # fmt: skip


if __name__ == "__main__":
    main()
