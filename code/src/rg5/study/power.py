"""A priori sample-size and power analysis for the main study, from pilot data only.

The main-study quotas (250 targets per stratum, at most 3 function and 5 class targets
per repository and stratum) were fixed from the pilot. This module recomputes that
analysis so the paper can report it:

* Paired binary outcomes on the same targets (model vs. model, condition vs. condition,
  repair arm vs. no edit) are compared with McNemar's test. Its power depends on the
  share of discordant pairs, psi, which we estimate from the pilot as the discordance
  between pairs of models on the same targets (the pilot had no context conditions).
* Targets are clustered in repositories. The design effect is 1 + (m - 1) * ICC, with the
  observed-scale ICC of passing between repositories (one-way ANOVA estimator) and m the
  mean number of targets per repository in a split.
* Sample size for McNemar's test follows Connor (1987):
  n = [z_{1-a/2} sqrt(psi) + z_{1-b} sqrt(psi - d^2)]^2 / d^2, inflated by the design
  effect. We report the minimum detectable difference d at 80% power for the realised
  sample sizes, at alpha = .05 and at the Bonferroni level of the planned family
  (.05 / 7: seven context contrasts per model and stratum in the original plan).

Usage: python -m rg5.study.power [--pilot pilot/evaluations.jsonl.gz] [--out power.json]
"""

from __future__ import annotations

import argparse
import gzip
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import norm


def load_pilot(path: Path, excluded: Path | None) -> pd.DataFrame:
    rows = [json.loads(line) for line in gzip.open(path)]
    df = pd.DataFrame(rows)
    # One evaluation per model and target (later reruns supersede earlier ones).
    df = df.drop_duplicates(["model", "target_id"], keep="last")
    if excluded is not None and excluded.exists():
        bad = set(pd.read_csv(excluded).target_id)
        df = df[~df.target_id.isin(bad)]
    df["passed"] = (df.outcome == "pass").astype(int)
    return df


def icc_anova(y: np.ndarray, groups: np.ndarray) -> float:
    """One-way ANOVA ICC(1) for unbalanced groups, truncated at 0."""
    d = pd.DataFrame({"y": y, "g": groups})
    k = d.g.nunique()
    n = len(d)
    sizes = d.groupby("g").size().to_numpy()
    n0 = (n - (sizes**2).sum() / n) / (k - 1)
    grand = d.y.mean()
    means = d.groupby("g").y.mean()
    ssb = (sizes * (means.to_numpy() - grand) ** 2).sum()
    ssw = ((d.y - d.g.map(means)) ** 2).sum()
    msb = ssb / (k - 1)
    msw = ssw / (n - k)
    return float(max(0.0, (msb - msw) / (msb + (n0 - 1) * msw)))


def mcnemar_n(d: float, psi: float, alpha: float, power: float = 0.8) -> float:
    za, zb = norm.ppf(1 - alpha / 2), norm.ppf(power)
    return (za * np.sqrt(psi) + zb * np.sqrt(psi - d * d)) ** 2 / (d * d)


def mcnemar_mdd(n_eff: float, psi: float, alpha: float, power: float = 0.8) -> float:
    """Smallest difference in paired proportions detectable with n_eff independent pairs."""
    return float(brentq(lambda d: mcnemar_n(d, psi, alpha, power) - n_eff, 1e-4, np.sqrt(psi) - 1e-6))


def analyse(df: pd.DataFrame, cluster_sizes: dict[str, float], ns: dict[str, int]) -> dict:
    out: dict = {"pilot": {"targets": int(df.target_id.nunique()), "repos": int(df.repo.nunique()),
                           "evaluations": int(len(df))}}
    # Discordance between models on the same targets.
    wide = df.pivot_table(index="target_id", columns="model", values="passed")
    psis = {}
    for a, b in itertools.combinations(sorted(wide.columns), 2):
        pair = wide[[a, b]].dropna()
        psis[f"{a}|{b}"] = float((pair[a] != pair[b]).mean())
    vals = np.array(list(psis.values()))
    out["psi"] = {"pairs": psis, "min": float(vals.min()), "median": float(np.median(vals)),
                  "max": float(vals.max())}
    # Repository ICC of passing, per model.
    iccs = {m: icc_anova(g.passed.to_numpy(), g.repo.to_numpy()) for m, g in df.groupby("model")}
    ic = np.array(list(iccs.values()))
    out["icc"] = {"per_model": iccs, "min": float(ic.min()), "median": float(np.median(ic)),
                  "max": float(ic.max())}
    psi = float(np.max(vals))  # conservative: the largest discordance needs the most pairs
    icc = float(np.max(ic))  # conservative: the largest clustering
    out["assumed"] = {"psi": psi, "icc": icc}
    res = {}
    for name, n in ns.items():
        m = cluster_sizes[name]
        deff = 1 + (m - 1) * icc
        n_eff = n / deff
        res[name] = {
            "n": n, "targets_per_repo": m, "design_effect": deff, "n_effective": n_eff,
            "mdd_alpha_05": mcnemar_mdd(n_eff, psi, 0.05),
            "mdd_alpha_05_over_7": mcnemar_mdd(n_eff, psi, 0.05 / 7),
        }
    out["minimum_detectable_difference"] = res
    # Targets needed for 5 and 10 percentage points at the planned Bonferroni level.
    m = cluster_sizes["stratum"]
    deff = 1 + (m - 1) * icc
    out["required_n"] = {f"{int(d * 100)}pp": float(mcnemar_n(d, psi, 0.05 / 7) * deff)
                         for d in (0.05, 0.10)}
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", type=Path, default=Path("pilot/evaluations.jsonl.gz"))
    ap.add_argument("--excluded", type=Path, default=Path("pilot/oracle_excluded.csv"))
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    df = load_pilot(a.pilot, a.excluded)
    # Realised sizes of the main study: test 968 targets / 124 repositories, a stratum
    # 250 targets (cap of 3 function or 5 class targets per repository and stratum), and
    # the RQ4 confirmation sample 600 / 83.
    ns = {"stratum": 250, "test": 968, "confirmation": 600}
    cluster = {"stratum": 3.0, "test": 968 / 124, "confirmation": 600 / 83}
    res = analyse(df, cluster, ns)
    txt = json.dumps(res, indent=2)
    if a.out:
        a.out.write_text(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
