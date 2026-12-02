"""Split the main-study repositories into test, dev and train (repository level).

Rules (Sumit, 2026-11-12): only repos whose canonical build passes in the final RealEval
build (frozen with rg5.data.repo_list), minus the pilot repos (method development) and minus
repos without a license (so every target, generation and evaluation can be released).

Each eligible repo gets a seeded random rank. Test takes repos in rank order, then dev,
then train gets the rest. The test and dev pools carry headroom over the target counts
(the proposal needs ~100 test and ~30 dev repos), because target extraction later fills the
granularity x dependency strata repo by repo in rank order and skips repos that cannot
contribute; unused pool repos are never moved to train, so train stays disjoint from any
repo that could have been in test or dev.

    python -m rg5.data.split --frozen data/frozen-2026-11-12 --pilot pilot/repos.csv \
        --out study
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

SEED = 20261112
TEST_POOL = 150
DEV_POOL = 45


def eligible(repos: pd.DataFrame, pilot: set[str]) -> pd.DataFrame:
    keep = ~repos["full_name"].isin(pilot) & repos["license_spdx"].notna()
    return repos[keep]


def split(repos: pd.DataFrame, pilot: set[str], test_pool: int = TEST_POOL,
          dev_pool: int = DEV_POOL, seed: int = SEED) -> pd.DataFrame:  # fmt: skip
    pool = eligible(repos, pilot).sort_values("full_name").reset_index(drop=True)
    if len(pool) < test_pool + dev_pool + 1:
        raise ValueError(f"only {len(pool)} eligible repos")
    order = pool.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    order["rank"] = range(len(order))
    order["split"] = "train"
    order.loc[order["rank"] < test_pool + dev_pool, "split"] = "dev"
    order.loc[order["rank"] < test_pool, "split"] = "test"
    return order


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m rg5.data.split")
    p.add_argument("--frozen", type=Path, required=True)
    p.add_argument("--pilot", type=Path, default=Path("pilot/repos.csv"))
    p.add_argument("--out", type=Path, default=Path("study"))
    p.add_argument("--test-pool", type=int, default=TEST_POOL)
    p.add_argument("--dev-pool", type=int, default=DEV_POOL)
    args = p.parse_args(argv)

    repos = pd.read_parquet(args.frozen / "repos.parquet")
    pilot = set(pd.read_csv(args.pilot)["full_name"])
    missing = pilot - set(repos["full_name"])
    out = split(repos, pilot, args.test_pool, args.dev_pool)
    manifest = json.loads((args.frozen / "manifest.json").read_text())
    summary = {
        "frozen": {k: manifest[k] for k in ("dataset", "dataset_revision", "passing_repos")},
        "seed": SEED,
        "excluded_pilot": len(pilot) - len(missing),
        "pilot_not_in_frozen": sorted(missing),
        "excluded_unlicensed": int(
            (~repos["full_name"].isin(pilot) & repos["license_spdx"].isna()).sum()
        ),
        "eligible": len(out),
        "splits": out["split"].value_counts().to_dict(),
    }
    args.out.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out / "repos.csv", index=False)
    (args.out / "split_manifest.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
