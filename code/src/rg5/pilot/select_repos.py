"""Pick the pilot repositories from the frozen build-passing list.

Pilot rules (Sumit, 2026-11-10): 20 repos, Python 3.13 only, taken from the 615 repos that
passed in the Nov 6 upload. Extra filters keep the pilot cheap and informative: a suite
that finishes in <= 2 minutes, at least 30 tests, and a mid-sized code base. Four spares
are drawn in case a repo fails to rebuild on Narval. Pilot repos are recorded so the main
study can keep them out of its test split.

    python -m rg5.pilot.select_repos --frozen data/frozen --out data/pilot
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

SEED = 20261111


def eligible(df: pd.DataFrame) -> pd.DataFrame:
    n_defs = df["n_functions"] + df["n_methods"]
    keep = (
        (df["python"] == "3.13")
        & (df["seconds"] <= 120)
        & (df["tests"] >= 30)
        & n_defs.between(40, 1500)
        & (df["n_classes"] >= 3)
        & (df["py_files"] <= 200)
    )
    return df[keep]


def select(df: pd.DataFrame, n: int, spares: int, seed: int = SEED) -> pd.DataFrame:
    pool = eligible(df).sort_values("full_name")
    picked = pool.sample(n=min(n + spares, len(pool)), random_state=seed).reset_index(drop=True)
    picked["role"] = ["pilot"] * min(n, len(picked)) + ["spare"] * max(0, len(picked) - n)
    return picked


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m rg5.pilot.select_repos")
    p.add_argument("--frozen", type=Path, default=Path("data/frozen"))
    p.add_argument("--out", type=Path, default=Path("data/pilot"))
    p.add_argument("-n", type=int, default=20)
    p.add_argument("--spares", type=int, default=4)
    args = p.parse_args(argv)
    df = pd.read_parquet(args.frozen / "repos.parquet")
    print(f"eligible: {len(eligible(df))} of {len(df)}")
    picked = select(df, args.n, args.spares)
    args.out.mkdir(parents=True, exist_ok=True)
    picked.to_csv(args.out / "repos.csv", index=False)
    print(
        picked[["full_name", "role", "tests", "seconds", "n_functions", "n_methods", "n_classes"]]
    )


if __name__ == "__main__":
    main()
