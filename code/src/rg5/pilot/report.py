"""Pilot analysis: error rates, error types, repo-level ICC and a power estimate.

    python -m rg5.pilot.report --evals runs/evaluations/evaluations.jsonl \
        --targets data/pilot/targets.jsonl --excluded pilot/oracle_excluded.csv --out runs/report

Writes summary.json and a few CSV tables. Definitions:
* pass = all covering tests pass with the generated target spliced in (greedy, pass@1).
* RQ1 error = a test failure whose exception is AttributeError or TypeError (the "syntax
  right, attributes/types wrong" class), split by whether the raising frame lies inside
  the generated lines.
* ICC = latent-scale intraclass correlation of failure within repos, from a random-
  intercept logistic model: var_u / (var_u + pi^2/3), plus the ANOVA estimator.
* Power: McNemar test for paired conditions (RQ2/RQ3), with alpha Bonferroni-corrected for
  7 comparisons, sample size deflated by the design effect 1 + (m - 1) * ICC.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

RQ1_TYPES = {"AttributeError", "TypeError"}
NAME_TYPES = {"NameError", "ImportError", "ModuleNotFoundError", "UnboundLocalError"}


def error_class(row) -> str:
    if row["outcome"] == "pass":
        return "pass"
    if row["outcome"] in ("syntax_error", "no_target", "timeout"):
        return row["outcome"]
    exc = row.get("exception") or "Unknown"
    if exc in RQ1_TYPES:
        return exc
    if exc in NAME_TYPES:
        return "Name/ImportError"
    if exc in ("AssertionError", "Failed"):
        return "AssertionError"
    return "other_exception"


def icc_anova(df: pd.DataFrame, y: str = "fail", group: str = "repo") -> float:
    """One-way ANOVA ICC estimator for a binary outcome (unbalanced groups)."""
    g = df.groupby(group)[y]
    k, n = g.ngroups, len(df)
    n0 = (n - (g.size() ** 2).sum() / n) / (k - 1)
    grand = df[y].mean()
    msb = (g.size() * (g.mean() - grand) ** 2).sum() / (k - 1)
    msw = ((df[y] - g.transform("mean")) ** 2).sum() / (n - k)
    return float(max(0.0, (msb - msw) / (msb + (n0 - 1) * msw)))


def icc_latent(df: pd.DataFrame) -> float | None:
    """Latent ICC from a Bayesian random-intercept logistic model (variational fit)."""
    try:
        from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM

        m = BinomialBayesMixedGLM.from_formula("fail ~ 1", {"repo": "0 + C(repo)"}, df)
        r = m.fit_vb()
        sd = float(np.exp(r.vcp_mean[0]))
        return sd**2 / (sd**2 + math.pi**2 / 3)
    except Exception:  # noqa: BLE001 - report without it rather than crash
        return None


def mcnemar_power(n: float, delta: float, psi: float, alpha: float) -> float:
    """Power of a two-sided McNemar test (Connor 1987 approximation).
    delta = p10 - p01 (difference in pass rates), psi = p10 + p01 (discordant share)."""
    if psi <= delta or n <= 0:
        return float("nan")
    za = stats.norm.ppf(1 - alpha / 2)
    zb = (math.sqrt(n) * delta - za * math.sqrt(psi)) / math.sqrt(psi - delta**2)
    return float(stats.norm.cdf(zb))


def rate_table(df: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    g = df.groupby(by)
    t = pd.DataFrame({"n": g.size(), "pass_rate": g["pass"].mean()})
    t["rq1_error_rate"] = g["rq1_error"].mean()
    return t.round(3)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m rg5.pilot.report")
    p.add_argument("--evals", type=Path, required=True)
    p.add_argument("--targets", type=Path, required=True)
    p.add_argument("--excluded", type=Path)
    p.add_argument("--out", type=Path, default=Path("runs/report"))
    args = p.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)

    ev = pd.read_json(args.evals, lines=True)
    tg = pd.read_json(args.targets, lines=True)[["target_id", "n_deps", "n_lines"]]
    if args.excluded and args.excluded.exists():
        ev = ev[~ev["target_id"].isin(pd.read_csv(args.excluded)["target_id"])]
    ev = ev.drop(columns=["n_deps"], errors="ignore").merge(tg, on="target_id", how="left")
    median_deps = float(tg["n_deps"].median())
    ev["deps_stratum"] = np.where(ev["n_deps"] <= median_deps, "few", "many")
    ev["pass"] = (ev["outcome"] == "pass").astype(int)
    ev["fail"] = 1 - ev["pass"]
    ev["error_class"] = ev.apply(error_class, axis=1)
    ev["rq1_error"] = ev["error_class"].isin(RQ1_TYPES).astype(int)
    if "in_generated_code" not in ev:
        ev["in_generated_code"] = False
    if "raised_in_generated" not in ev:
        ev["raised_in_generated"] = False
    # raised directly in a generated line (the raising frame), not just generated code on the stack
    ev["rq1_in_gen"] = (ev["rq1_error"] == 1) & ev["raised_in_generated"].fillna(False).astype(bool)

    # Targets every model has an evaluation for (some models skip over-long prompts when run
    # with a smaller context budget); cross-model comparisons use this common subset.
    n_models = ev["model"].nunique()
    per_target = ev.groupby("target_id")["model"].nunique()
    common_ids = set(per_target[per_target == n_models].index)
    ev["in_common"] = ev["target_id"].isin(common_ids)
    by_model_common = rate_table(ev[ev["in_common"]], ["model"])
    by_model_common.to_csv(args.out / "by_model_common.csv")

    by_model = rate_table(ev, ["model"])
    by_model["rq1_in_generated_rate"] = ev.groupby("model")["rq1_in_gen"].mean().round(3)
    by_gran = rate_table(ev, ["model", "granularity"])
    by_deps = rate_table(ev, ["model", "deps_stratum"])
    by_doc = rate_table(ev, ["model", "has_docstring"])
    classes = pd.crosstab(ev["model"], ev["error_class"])
    for name, t in [("by_model", by_model), ("by_granularity", by_gran), ("by_deps", by_deps),
                    ("by_docstring", by_doc), ("error_classes", classes)]:  # fmt: skip
        t.to_csv(args.out / f"{name}.csv")

    exc_msgs = ev[ev["rq1_error"] == 1][
        ["model", "repo", "target_id", "exception", "message", "in_generated_code"]
    ]
    exc_msgs.to_csv(args.out / "rq1_errors.csv", index=False)

    # ICC per model and pooled (model as fixed effect is ignored in the pooled ANOVA ICC)
    icc = {
        m: {"anova": round(icc_anova(d), 3), "latent": icc_latent(d)}
        for m, d in ev.groupby("model")
    }
    for v in icc.values():
        v["latent"] = None if v["latent"] is None else round(v["latent"], 3)
    pooled = float(
        np.nanmedian([v["latent"] if v["latent"] is not None else v["anova"] for v in icc.values()])
    )

    # Power for the main study design: 4 strata x 250 targets, ~10 targets per repo
    alpha = 0.05 / 7
    m_per_repo = 10
    deff = 1 + (m_per_repo - 1) * pooled
    power = []
    for n in (250, 500, 1000):
        for delta in (0.05, 0.08, 0.10):
            for psi in (0.15, 0.25, 0.35):
                power.append({"n_targets": n, "n_effective": round(n / deff, 1), "delta": delta, "psi": psi,
                              "power": round(mcnemar_power(n / deff, delta, psi, alpha), 3)})  # fmt: skip
    pd.DataFrame(power).to_csv(args.out / "power.csv", index=False)

    # RQ1 needs ~100 AttributeError/TypeError cases per model and type for patching
    need = {}
    per_target = len(ev) / max(ev["model"].nunique(), 1)
    for m, d in ev.groupby("model"):
        for exc in sorted(RQ1_TYPES):
            rate = (d["error_class"] == exc).mean()
            need[f"{m}:{exc}"] = {"rate": round(float(rate), 4),
                                  "targets_for_100": (math.ceil(100 / rate) if rate > 0 else None)}  # fmt: skip

    summary = {
        "n_evaluations": len(ev),
        "n_targets": int(ev["target_id"].nunique()),
        "targets_per_model": per_target,
        "n_repos": int(ev["repo"].nunique()),
        "median_deps": median_deps,
        "by_model": by_model.reset_index().to_dict(orient="records"),
        "n_common_targets": len(common_ids),
        "by_model_common": by_model_common.reset_index().to_dict(orient="records"),
        "error_classes": classes.reset_index().to_dict(orient="records"),
        "icc": icc,
        "icc_used": round(pooled, 3),
        "design_effect": round(deff, 2),
        "targets_needed_for_100_rq1_errors": need,
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
