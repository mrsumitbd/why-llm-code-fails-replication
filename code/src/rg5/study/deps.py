"""Sensitivity of the RQ1 behavioural model to the few/many dependency split.

The strata split targets at the median number of repository names they depend on (more
than 2 for functions, more than 7 for classes). Here the population-averaged model of
passing (GEE, exchangeable within repository, as in rg5.study.rq1.fit_gee) is refitted
with the dependency count itself (log2(1 + n_deps), centred within granularity) and with
within-granularity tertiles instead of the median split, and the model contrasts are
compared with those of the median-split fit.

    python -m rg5.study.deps --outcomes runs/rq1/test/outcomes.csv --out runs/rq1/test/deps.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def fit(d, dep_term: str) -> dict:
    import numpy as np
    import statsmodels.api as sm
    import statsmodels.formula.api as smf

    f = f"y ~ C(model, Treatment('qwen25-coder-7b')) + C(granularity) + {dep_term}"
    r = smf.gee(f, "repo", d, family=sm.families.Binomial(),
                cov_struct=sm.cov_struct.Exchangeable()).fit()  # fmt: skip
    ci = r.conf_int()
    return {k: {"or": float(np.exp(v)), "ci95": [float(np.exp(x)) for x in ci.loc[k]],
                "p": float(r.pvalues[k])}
            for k, v in r.params.items() if k != "Intercept"}  # fmt: skip


def main(argv: list[str] | None = None) -> None:
    import numpy as np
    import pandas as pd

    p = argparse.ArgumentParser(prog="python -m rg5.study.deps")
    p.add_argument("--outcomes", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    d = pd.read_csv(a.outcomes)
    d = d.assign(y=(d.outcome == "pass").astype(int)).sort_values("repo")
    d["log2_deps"] = np.log2(1 + d.n_deps)
    d["log2_deps_c"] = d.log2_deps - d.groupby("granularity").log2_deps.transform("mean")
    d["deps_tertile"] = d.groupby("granularity").n_deps.transform(
        lambda x: pd.qcut(x.rank(method="first"), 3, labels=["low", "mid", "high"]))
    res = {"median_split": fit(d, "C(deps)"),
           "log2_count": fit(d, "log2_deps_c"),
           "tertiles": fit(d, "C(deps_tertile, Treatment('low'))")}
    a.out.write_text(json.dumps(res, indent=1))
    for k, v in res.items():
        print(k, {t: (round(x["or"], 2), [round(c, 2) for c in x["ci95"]]) for t, x in v.items()})


if __name__ == "__main__":
    main()
