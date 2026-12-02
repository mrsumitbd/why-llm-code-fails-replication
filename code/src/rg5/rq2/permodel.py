"""RQ2b per-model breakdown of the error-vs-control token measures (attribution and lens).

rg5.study.mechanism pools the five models (model fixed effect) when it compares error
tokens with their matched controls. This reports the same comparison per model, from its
`tokens.csv`, so the paper can show whether every model has the late-MLP deficit:

1. paired differences (error - control, one pair per case) per model x subset x measure,
   with a repository-cluster bootstrap 95% CI and a bootstrap p-value; Benjamini-Hochberg
   across all per-model tests. Subsets: all pairs, correct name in / not in the prompt
   (controls are matched on that), and each behavioural outcome with enough pairs.
   Also run on pairs whose replay reproduces the generated token.
2. (statsmodels) the same error effect at equal confidence, per model: OLS of the measure on
   error + a B-spline in final_logprob, repo-clustered SEs (a conservative lower bound,
   since confidence is partly downstream of the measures).
3. (statsmodels) heterogeneity: pooled mixed model `y ~ error * C(model) + (1 | repo)`,
   Wald test that the error effect is the same in all models.

Numpy only for (1); (2) and (3) are skipped when statsmodels is missing.

    python -m rg5.rq2.permodel --tokens runs/rq1/test/mech/tokens.csv \
        --out runs/rq2/permodel/test
"""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

MEASURES = ("mlp_late", "attn_late", "final_logprob", "first_top1_frac")
OPTIONAL = ("attn_emitted_mean", "attn_emitted_max", "attn_prompt_mean")
MIN_PAIRS = 20


def pairs(df):
    """One row per case: the error token's in_prompt/outcome/repo and error - control per
    measure. Cases without both roles are dropped."""
    import pandas as pd

    cols = [m for m in (*MEASURES, *OPTIONAL) if m in df]
    for c in cols:
        df = df.assign(**{c: pd.to_numeric(df[c], errors="coerce")})
    e = df[df.error == 1].set_index("case")
    c = df[df.error == 0].set_index("case")
    both = e.index.intersection(c.index)
    e, c = e.loc[both], c.loc[both]
    out = pd.DataFrame({"model": e.model, "repo": e.repo, "outcome": e.outcome,
                        "in_prompt": e.in_prompt.astype(int),
                        "replay_agrees": e.replay_agrees.astype(bool)
                        & c.replay_agrees.astype(bool)})  # fmt: skip
    for m in cols:
        out[m] = e[m] - c[m]
    return out.reset_index()


def boot(values, groups, n_boot: int = 2000, seed: int = 0) -> dict:
    """Mean with a repo-cluster bootstrap CI and a two-sided bootstrap p-value."""
    import numpy as np

    v = np.asarray(values, dtype=float)
    ok = ~np.isnan(v)
    v, g = v[ok], np.asarray(groups)[ok]
    if len(v) == 0:
        return {"n": 0}
    reps = sorted(set(g))
    idx = {r: np.where(g == r)[0] for r in reps}
    rng = np.random.default_rng(seed)
    b = np.array([v[np.concatenate([idx[r] for r in rng.choice(reps, len(reps))])].mean()
                  for _ in range(n_boot)])  # fmt: skip
    p = min(1.0, 2 * min((b <= 0).mean(), (b >= 0).mean()) + 1 / n_boot)
    return {"n": len(v), "repos": len(reps), "mean": round(float(v.mean()), 4),
            "ci95": [round(float(np.quantile(b, 0.025)), 4),
                     round(float(np.quantile(b, 0.975)), 4)], "p": p}  # fmt: skip


def subsets(p):
    yield "all", p
    yield "in_prompt", p[p.in_prompt == 1]
    yield "not_in_prompt", p[p.in_prompt == 0]
    for o, g in p.groupby("outcome"):
        yield f"outcome:{o}", g


def breakdown(p, n_boot: int = 2000) -> list[dict]:
    from rg5.study.mechanism import bh

    rows = []
    for model, pm in p.groupby("model"):
        for name, s in subsets(pm):
            if len(s) < MIN_PAIRS:
                continue
            for m in [m for m in (*MEASURES, *OPTIONAL) if m in s]:
                if s[m].notna().sum() < MIN_PAIRS:
                    continue
                rows.append({"model": model, "subset": name, "measure": m,
                             **boot(s[m].values, s.repo.values, n_boot)})  # fmt: skip
    ok = [r for r in rows if "p" in r]
    for r, q in zip(ok, bh([r["p"] for r in ok]), strict=True):
        r["q"] = round(q, 5)
    return rows


def conf_adjusted(df) -> list[dict]:
    """Per model and measure: error effect at equal final confidence (repo-clustered OLS)."""
    import pandas as pd
    import statsmodels.formula.api as smf

    out = []
    for model, d0 in df.groupby("model"):
        for y in [m for m in MEASURES if m != "final_logprob"]:
            d = d0.assign(**{y: pd.to_numeric(d0[y], errors="coerce")}).dropna(subset=[y])
            if d.case.nunique() < 30:
                continue
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    f = smf.ols(f"{y} ~ error + bs(final_logprob, df=4)", d).fit(
                        cov_type="cluster", cov_kwds={"groups": pd.factorize(d.repo)[0]}
                    )
            except Exception as e:  # noqa: BLE001
                out.append({"model": model, "measure": y, "error": str(e)[:200]})
                continue
            lo, hi = f.conf_int().loc["error"]
            out.append({"model": model, "measure": y, "n_cases": int(d.case.nunique()),
                        "effect": round(float(f.params["error"]), 4),
                        "ci95": [round(float(lo), 4), round(float(hi), 4)],
                        "p": float(f.pvalues["error"])})  # fmt: skip
    return out


def heterogeneity(df) -> list[dict]:
    """Pooled mixed model with an error x model interaction: is the error effect equal
    across models? Wald chi2 on the interaction terms."""
    import numpy as np
    import pandas as pd
    import statsmodels.formula.api as smf
    from scipy.stats import chi2

    out = []
    for y in MEASURES:
        d = df.assign(**{y: pd.to_numeric(df[y], errors="coerce")}).dropna(subset=[y])
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                f = smf.mixedlm(f"{y} ~ error * C(model)", d, groups="repo").fit()
        except Exception as e:  # noqa: BLE001
            out.append({"measure": y, "error": str(e)[:200]})
            continue
        terms = [n for n in f.params.index if n.startswith("error:")]
        b = f.params[terms].values
        V = f.cov_params().loc[terms, terms].values
        stat = float(b @ np.linalg.solve(V, b))
        out.append({"measure": y, "wald_chi2": round(stat, 3), "df": len(terms),
                    "p": float(chi2.sf(stat, len(terms)))})  # fmt: skip
    return out


def table(rows: list[dict], subset: str) -> list[str]:
    models = sorted({r["model"] for r in rows})
    meas = [m for m in (*MEASURES, *OPTIONAL) if any(r["measure"] == m for r in rows)]
    md = ["| model | n | " + " | ".join(meas) + " |", "|---|---|" + "---|" * len(meas)]
    for mo in models:
        cell = {r["measure"]: r for r in rows if r["model"] == mo and r["subset"] == subset}
        if not cell:
            continue
        n = max(r["n"] for r in cell.values())

        def fmt(r):
            if r is None or "mean" not in r:
                return ""
            star = "*" if r.get("q", 1) < 0.05 else ""
            return f"{r['mean']:+.2f} [{r['ci95'][0]:+.2f}, {r['ci95'][1]:+.2f}]{star}"

        md.append(f"| {mo} | {n} | " + " | ".join(fmt(cell.get(m)) for m in meas) + " |")
    return md


def summarise(res: dict, split: str) -> str:
    note = (
        "Error - control per matched pair; repo-bootstrap 95% CI; * = BH q < .05 "
        "across all per-model tests. mlp_late / attn_late: summed direct logit "
        "attribution in the last third of layers; first_top1_frac: logit-lens depth."
    )
    md = [f"# RQ2b per-model breakdown ({split})", "", note, ""]
    for label in ("all", "replay_agrees"):
        rows = res[label]["breakdown"]
        subs = list(dict.fromkeys(r["subset"] for r in rows))
        for s in subs:
            md += [f"## {label}: {s}", "", *table(rows, s), ""]
    if res.get("conf_adjusted"):
        md += ["## At equal confidence (OLS + spline in final_logprob, repo-clustered)", "",
               "| model | measure | n | effect [95% CI] | p |", "|---|---|---|---|---|"]  # fmt: skip
        for r in res["conf_adjusted"]:
            if "effect" in r:
                md.append(f"| {r['model']} | {r['measure']} | {r['n_cases']} | "
                          f"{r['effect']:+.2f} [{r['ci95'][0]:+.2f}, {r['ci95'][1]:+.2f}] | "
                          f"{r['p']:.3g} |")  # fmt: skip
        md.append("")
    if res.get("heterogeneity"):
        md += ["## Does the error effect differ between models? (Wald on error x model)", ""]
        for r in res["heterogeneity"]:
            if "p" in r:
                md.append(f"- {r['measure']}: chi2({r['df']}) = {r['wald_chi2']}, p = {r['p']:.3g}")
        md.append("")
    return "\n".join(md)


def figure(rows: list[dict], path: Path, measures=("mlp_late", "attn_late")) -> None:
    import matplotlib
    import numpy as np

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    subs = ["in_prompt", "not_in_prompt"]
    models = sorted({r["model"] for r in rows})
    fig, axes = plt.subplots(1, len(measures), figsize=(4.2 * len(measures), 2.8), sharey=True)
    for ax, m in zip(np.atleast_1d(axes), measures, strict=True):
        for j, s in enumerate(subs):
            for i, mo in enumerate(models):
                r = next((r for r in rows if r["model"] == mo and r["subset"] == s
                          and r["measure"] == m and "mean" in r), None)  # fmt: skip
                if r is None:
                    continue
                yy = i + (j - 0.5) * 0.3
                ax.errorbar(r["mean"], yy, xerr=[[r["mean"] - r["ci95"][0]],
                                                 [r["ci95"][1] - r["mean"]]],
                            fmt="o" if j == 0 else "s", ms=4, capsize=2,
                            color=("#2a6fdb", "#d1495b")[j],
                            label=s.replace("_", " ") if i == 0 else None)  # fmt: skip
        ax.axvline(0, color="0.6", lw=0.8)
        ax.set_title(m.replace("_", " "))
        ax.set_xlabel("error - control (logit attribution)")
    ax0 = np.atleast_1d(axes)[0]
    ax0.set_yticks(range(len(models)), models)
    ax0.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    import pandas as pd

    ap = argparse.ArgumentParser(prog="python -m rg5.rq2.permodel")
    ap.add_argument("--tokens", type=Path, required=True, help="rg5.study.mechanism tokens.csv")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args(argv)

    df = pd.read_csv(args.tokens)
    p = pairs(df)
    res = {"all": {"breakdown": breakdown(p, args.n_boot)},
           "replay_agrees": {"breakdown": breakdown(p[p.replay_agrees], args.n_boot)}}  # fmt: skip
    try:
        import statsmodels  # noqa: F401

        res["conf_adjusted"] = conf_adjusted(df)
        res["heterogeneity"] = heterogeneity(df)
    except ImportError:
        print("statsmodels missing: skipping confidence-adjusted and heterogeneity models")
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "permodel.json").write_text(json.dumps(res, indent=1, default=float))
    md = summarise(res, args.split)
    (args.out / "permodel.md").write_text(md)
    try:
        figure(res["all"]["breakdown"], args.out / "permodel_attribution.pdf")
    except ImportError:
        print("matplotlib missing: no figure")
    print(md)


if __name__ == "__main__":
    main()
