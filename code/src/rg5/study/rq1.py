"""RQ1 (what fails): outcome taxonomy of the main-study generations and its statistics.

Unit: one greedy generation of one model for one frozen target (study/targets_{test,dev}).
Every evaluation gets exactly one outcome (rg5.pilot.additions.outcome, the categories
accepted with Sumit on 2026-11-11):

    pass | wrong_behaviour (AssertionError) | runtime:raised_in_generated |
    runtime:deeper_via_generated | runtime:outside_generated (interface mismatch) |
    syntax:genuine | syntax:prose_answer | repetition_loop | truncated | timeout | no_target

plus `killed` (the test process died from a signal, e.g. out of memory; an environment
outcome like timeout, not a model failure)

plus, for runtime failures, the exception type. Test is the confirmatory split; dev is
summarised the same way but only used to choose things (it is never pooled with test).

Statistics (per split, per outcome category with enough events):

- rates per model with 95% CIs from a repo-cluster bootstrap (targets of one repo are not
  independent; pilot ICC about 0.03);
- binary logistic models y = [outcome == c] ~ model + granularity + dependency stratum:
  (a) GEE with an exchangeable working correlation within repo (population-averaged,
      cluster-robust Wald tests): pairwise model contrasts, Holm-corrected across every
      contrast x category of the split;
  (b) mixed-effects logistic regression with a repo random intercept (statsmodels
      BinomialBayesMixedGLM, variational Bayes): the conditional odds ratios, reported
      next to (a) as the random-effects view; a target random intercept is added when
      --target-re is given (crossed repo/target effects);
- pass vs fail between every pair of models on the same targets: exact McNemar, Holm.

    python -m rg5.study.rq1 outcomes --evals runs/study/evals/test.jsonl \
        --targets study/targets_test.jsonl --gens runs/study/generations --out runs/rq1/test
    python -m rg5.study.rq1 stats --outcomes runs/rq1/test/outcomes.csv --out runs/rq1/test

RQ2 hand-off (token and divergence cases with controls matched on in-prompt status, the
contrast pairs for the RQ2b/2c direction ablation): run rg5.rq1.locate once per split, so a
direction fitted on dev cases can be judged on test cases:

    python -m rg5.rq1.locate --evals runs/study/evals/dev.jsonl \
        --targets study/targets_dev.jsonl --gens runs/study/generations --out runs/rq1/dev
"""

from __future__ import annotations

import argparse
import json
import warnings
from collections import Counter
from itertools import combinations
from pathlib import Path

MODELS = ["qwen25-coder-7b", "deepseek-coder-6.7b", "codellama-7b", "llama31-8b", "starcoder2-7b"]
CATEGORIES = ["pass", "wrong_behaviour", "runtime:raised_in_generated",
              "runtime:deeper_via_generated", "runtime:outside_generated", "syntax:genuine",
              "syntax:prose_answer", "repetition_loop", "truncated", "timeout", "killed",
              "no_target"]  # fmt: skip
# Coarse view used in the paper's headline figure.
GROUP = {"pass": "pass", "wrong_behaviour": "wrong behaviour",
         "runtime:raised_in_generated": "crash in generated code",
         "runtime:deeper_via_generated": "crash in generated code",
         "runtime:outside_generated": "interface mismatch",
         "syntax:genuine": "syntax", "syntax:prose_answer": "no code",
         "no_target": "no code", "repetition_loop": "degenerate", "truncated": "degenerate",
         "timeout": "timeout", "killed": "timeout"}  # fmt: skip
MIN_EVENTS = 20  # fewest events of a category in a split to fit a model for it


def _rows(path: Path) -> list[dict]:
    import gzip

    op = gzip.open if path.suffix == ".gz" else open
    with op(path, "rt") as f:
        return [json.loads(ln) for ln in f if ln.strip()]


def stratum_thresholds(targets_path: Path) -> dict[str, float]:
    m = json.loads(targets_path.with_name(targets_path.stem + "_manifest.json").read_text())
    thr = m.get("thresholds") or m.get("dependency_thresholds")
    if not thr:
        raise SystemExit(f"no dependency thresholds in the manifest of {targets_path}")
    return {k: float(v) for k, v in thr.items()}


def killed(r: dict) -> bool:
    """The test process died from a signal (e.g. Slurm's OOM killer), not a test failure:
    pytest itself only exits 0-5; apptainer reports a killed child as 128 + signal."""
    rc = r.get("pytest_exit")
    return r.get("outcome") == "test_fail" and rc is not None and (rc < 0 or rc > 5)


def outcomes(args) -> None:
    import pandas as pd

    from rg5.pilot.additions import outcome, syntax_kinds
    from rg5.rq1.locate import load_gens

    targets = {t["target_id"]: t for t in _rows(args.targets)}
    evals = [r for r in _rows(args.evals) if r["target_id"] in targets]
    gens = load_gens(args.gens)
    missing = [r["gen_key"] for r in evals if r["gen_key"] not in gens]
    if missing:
        raise SystemExit(f"{len(missing)} evaluations have no generation record")
    thr = stratum_thresholds(args.targets)
    sk = syntax_kinds(evals, targets, gens)
    rows = []
    for r in evals:
        t = targets[r["target_id"]]
        g = "class" if t["granularity"] == "class" else "function"
        o = "killed" if killed(r) else outcome(r, sk)
        rows.append({
            "split": args.targets.stem.removeprefix("targets_"), "model": r["model"],
            "target_id": r["target_id"], "repo": r["repo"], "granularity": g,
            "deps": "many" if int(t["n_deps"]) > thr[g] else "few", "n_deps": t["n_deps"],
            "outcome": o, "group": GROUP[o],
            "exception": r.get("exception") if o.startswith("runtime") else None,
            "finish_reason": r.get("finish_reason"), "test_seconds": r.get("test_seconds"),
        })  # fmt: skip
    df = pd.DataFrame(rows)
    per = df.groupby("model").target_id.nunique()
    if per.nunique() > 1 or per.iloc[0] != len(targets):
        print(f"WARNING: targets per model differ from {len(targets)}: {per.to_dict()}")
    args.out.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out / "outcomes.csv", index=False)
    head = f"# RQ1 outcomes ({df.split.iloc[0]}: {len(targets)} targets, {df.repo.nunique()} repos)"
    md = [head, ""]
    for col, cats in (("outcome", CATEGORIES), ("group", list(dict.fromkeys(GROUP.values())))):
        tab = pd.crosstab(df[col], df.model).reindex(index=cats, columns=MODELS, fill_value=0)
        pct = (100 * tab / tab.sum()).round(1)
        md += [f"## {col} (count, % of the model's generations)", "",
               "| " + col + " | " + " | ".join(MODELS) + " |", "|---|" + "---|" * len(MODELS)]  # fmt: skip
        for c in cats:
            md.append(f"| {c} | " + " | ".join(f"{tab.at[c, m]} ({pct.at[c, m]})" for m in MODELS) + " |")  # fmt: skip
        md.append("")
    exc = df[df.exception.notna()]
    top = exc.exception.value_counts().head(12).index
    tab = pd.crosstab(exc.exception, exc.model).reindex(index=top, columns=MODELS, fill_value=0)
    md += ["## Runtime failures by exception type (top 12)", "",
           "| exception | " + " | ".join(MODELS) + " |", "|---|" + "---|" * len(MODELS)]  # fmt: skip
    md += [f"| {e} | " + " | ".join(str(tab.at[e, m]) for m in MODELS) + " |" for e in top]
    (args.out / "outcomes.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


def cluster_bootstrap(df, cat: str, n_boot: int, seed: int = 0) -> dict:
    """Per-model rate of `cat` with a 95% percentile CI, resampling repos."""
    import numpy as np

    rng = np.random.default_rng(seed)
    y = (df.outcome == cat) if cat in CATEGORIES else (df.group == cat)
    g = df.assign(y=y.astype(int)).groupby(["repo", "model"]).y.agg(["sum", "count"]).unstack()
    s, n = g["sum"].fillna(0).to_numpy(), g["count"].fillna(0).to_numpy()
    idx = rng.integers(0, len(g), size=(n_boot, len(g)))
    boots = s[idx].sum(1) / n[idx].sum(1)
    out = {}
    for j, m in enumerate(g["sum"].columns):
        lo, hi = np.percentile(boots[:, j], [2.5, 97.5])
        out[m] = {"rate": s[:, j].sum() / n[:, j].sum(), "lo": lo, "hi": hi}
    return out


def holm(ps: list[float]) -> list[float]:
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, run = [0.0] * len(ps), 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - k) * ps[i]))
        adj[i] = run
    return adj


def fit_gee(df, cat: str) -> dict:
    import numpy as np
    import statsmodels.api as sm
    import statsmodels.formula.api as smf

    d = df.assign(y=(df.outcome == cat).astype(int)).sort_values("repo")
    f = "y ~ C(model, Treatment('qwen25-coder-7b')) + C(granularity) + C(deps)"
    fit = smf.gee(f, "repo", d, family=sm.families.Binomial(),
                  cov_struct=sm.cov_struct.Exchangeable()).fit()  # fmt: skip
    names = list(fit.params.index)

    def coef(m):
        return f"C(model, Treatment('qwen25-coder-7b'))[T.{m}]"

    contrasts = []
    for a, b in combinations(MODELS, 2):
        L = np.zeros(len(names))
        if a != MODELS[0]:
            L[names.index(coef(a))] += 1
        if b != MODELS[0]:
            L[names.index(coef(b))] -= 1
        t = fit.t_test(L)
        contrasts.append({"a": a, "b": b, "log_or": float(t.effect[0]),
                          "or": float(np.exp(t.effect[0])), "p": float(t.pvalue)})  # fmt: skip
    return {
        "terms": {k: {"or": float(np.exp(v)), "p": float(fit.pvalues[k])}
                  for k, v in fit.params.items() if k != "Intercept"},
        "within_repo_corr": float(fit.cov_struct.dep_params),
        "contrasts": contrasts,
    }  # fmt: skip


def fit_glmm(df, cat: str, target_re: bool) -> dict:
    import numpy as np
    from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM

    d = df.assign(y=(df.outcome == cat).astype(int))
    vc = {"repo": "0 + C(repo)"}
    if target_re:
        vc["target"] = "0 + C(target_id)"
    f = "y ~ C(model, Treatment('qwen25-coder-7b')) + C(granularity) + C(deps)"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = BinomialBayesMixedGLM.from_formula(f, vc, d).fit_vb()
    k = len(fit.fe_mean)
    names = fit.model.exog_names[:k]
    return {
        "terms": {n: {"or": float(np.exp(m)), "or_lo": float(np.exp(m - 1.96 * s)),
                      "or_hi": float(np.exp(m + 1.96 * s))}
                  for n, m, s in zip(names, fit.fe_mean, fit.fe_sd) if n != "Intercept"},
        "re_sd": {n: float(np.exp(v)) for n, v in zip(vc, fit.vcp_mean)},
    }  # fmt: skip


def mcnemar_pairs(df) -> list[dict]:
    from scipy.stats import binomtest

    w = df.assign(ok=df.outcome == "pass").pivot_table("ok", "target_id", "model", aggfunc="first")
    out = []
    for a, b in combinations([m for m in MODELS if m in w], 2):
        x = w[[a, b]].dropna()
        only_a = int((x[a] & ~x[b].astype(bool)).sum())
        only_b = int((x[b] & ~x[a].astype(bool)).sum())
        p = binomtest(only_a, only_a + only_b, 0.5).pvalue if only_a + only_b else 1.0
        out.append({"a": a, "b": b, "n": len(x), "pass_a": float(x[a].mean()),
                    "pass_b": float(x[b].mean()), "only_a": only_a, "only_b": only_b, "p": p})  # fmt: skip
    for r, q in zip(out, holm([r["p"] for r in out])):
        r["p_holm"] = q
    return out


def overlap(df) -> dict:
    """How many models pass each target (0..5): shared vs model-specific difficulty."""
    k = df.assign(ok=df.outcome == "pass").groupby("target_id").ok.sum()
    return {int(i): int(n) for i, n in sorted(Counter(k).items())}


def stats(args) -> None:
    import pandas as pd

    df = pd.read_csv(args.outcomes)
    res: dict = {"split": df.split.iloc[0], "n": len(df), "targets": df.target_id.nunique(),
                 "repos": df.repo.nunique(), "rates": {}, "gee": {}, "glmm": {}}  # fmt: skip
    for cat in CATEGORIES + sorted(set(GROUP.values()) - set(CATEGORIES)):
        res["rates"][cat] = cluster_bootstrap(df, cat, args.n_boot)
    fitted = [c for c in CATEGORIES if (df.outcome == c).sum() >= MIN_EVENTS]
    res["skipped_categories"] = [c for c in CATEGORIES if c not in fitted]
    for cat in fitted:
        try:
            res["gee"][cat] = fit_gee(df, cat)
        except Exception as e:  # noqa: BLE001 - report, don't stop the whole run
            res["gee"][cat] = {"error": f"{type(e).__name__}: {e}"}
        try:
            res["glmm"][cat] = fit_glmm(df, cat, args.target_re)
        except Exception as e:  # noqa: BLE001
            res["glmm"][cat] = {"error": f"{type(e).__name__}: {e}"}
    flat = [(c, x) for c, r in res["gee"].items() for x in r.get("contrasts", [])]
    for (_, x), q in zip(flat, holm([x["p"] for _, x in flat])):
        x["p_holm"] = q
    res["mcnemar_pass"] = mcnemar_pairs(df)
    res["models_passing_per_target"] = overlap(df)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "stats.json").write_text(json.dumps(res, indent=1, default=float))
    md = [f"# RQ1 statistics ({res['split']}: {res['targets']} targets, {res['repos']} repos)",
          "", "## Pass@1 per model (95% repo-cluster bootstrap CI)", ""]  # fmt: skip
    for m, r in res["rates"]["pass"].items():
        md.append(f"- {m}: {100 * r['rate']:.1f}% [{100 * r['lo']:.1f}, {100 * r['hi']:.1f}]")
    md += ["", "## Model contrasts per outcome (GEE, Holm across all contrasts; q < .05)", ""]
    for c, x in flat:
        if x["p_holm"] < 0.05:
            md.append(f"- {c}: {x['a']} vs {x['b']} OR {x['or']:.2f}, q={x['p_holm']:.3g}")
    md += ["", "## Pass, paired McNemar (Holm)", ""]
    for r in res["mcnemar_pass"]:
        md.append(f"- {r['a']} {100 * r['pass_a']:.1f}% vs {r['b']} {100 * r['pass_b']:.1f}%: "
                  f"{r['only_a']}/{r['only_b']} discordant, q={r['p_holm']:.3g}")  # fmt: skip
    md += ["", f"## Models passing each target: {res['models_passing_per_target']}", ""]
    (args.out / "stats.md").write_text("\n".join(md))
    print("\n".join(md))


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m rg5.study.rq1")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("outcomes")
    s.add_argument("--evals", type=Path, required=True)
    s.add_argument("--targets", type=Path, required=True)
    s.add_argument("--gens", type=Path, required=True)
    s.add_argument("--out", type=Path, required=True)
    s = sub.add_parser("stats")
    s.add_argument("--outcomes", type=Path, required=True)
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--n-boot", type=int, default=2000)
    s.add_argument("--target-re", action="store_true", help="add a target random intercept")
    args = p.parse_args(argv)
    {"outcomes": outcomes, "stats": stats}[args.cmd](args)


if __name__ == "__main__":
    main()
