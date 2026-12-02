import pandas as pd

from rg5.data.split import split


def _repos(n: int) -> pd.DataFrame:
    return pd.DataFrame({
        "full_name": [f"o/r{i}" for i in range(n)],
        "license_spdx": [None if i % 10 == 0 else "MIT" for i in range(n)],
    })  # fmt: skip


def test_excludes_pilot_and_unlicensed_and_is_disjoint():
    repos = _repos(300)
    pilot = {"o/r1", "o/r2"}
    out = split(repos, pilot, test_pool=50, dev_pool=20)
    assert not set(out["full_name"]) & pilot
    assert out["full_name"].isin(repos.loc[repos["license_spdx"].isna(), "full_name"]).sum() == 0
    assert out["full_name"].is_unique
    assert (out["split"] == "test").sum() == 50 and (out["split"] == "dev").sum() == 20
    assert (out.loc[out["split"] == "test", "rank"] < 50).all()


def test_deterministic_and_order_independent():
    repos = _repos(300)
    a = split(repos, set(), 50, 20)
    b = split(repos.sample(frac=1.0, random_state=1), set(), 50, 20)
    assert a[["full_name", "split", "rank"]].equals(b[["full_name", "split", "rank"]])
