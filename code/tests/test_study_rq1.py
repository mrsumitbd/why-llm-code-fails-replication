import numpy as np
import pandas as pd

from rg5.study import rq1


def _fake(tmp_path, n_targets=200, n_repos=25, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for t in range(n_targets):
        repo = f"r{t % n_repos}"
        gran = "class" if t % 2 else "function"
        for j, m in enumerate(rq1.MODELS):
            p_pass = 0.3 + 0.05 * j
            o = rng.choice(
                [
                    "pass",
                    "wrong_behaviour",
                    "runtime:raised_in_generated",
                    "runtime:outside_generated",
                ],
                p=[p_pass, 0.4 - 0.05 * j, 0.2, 0.1],
            )
            rows.append(
                {
                    "split": "test",
                    "model": m,
                    "target_id": f"t{t}",
                    "repo": repo,
                    "granularity": gran,
                    "deps": "many" if t % 3 else "few",
                    "outcome": o,
                    "group": rq1.GROUP[o],
                }
            )
    path = tmp_path / "outcomes.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def test_holm():
    assert rq1.holm([0.01, 0.04, 0.03]) == [0.03, 0.06, 0.06]


def test_stats_runs(tmp_path):
    path = _fake(tmp_path)
    rq1.main(["stats", "--outcomes", str(path), "--out", str(tmp_path), "--n-boot", "200"])
    import json

    res = json.loads((tmp_path / "stats.json").read_text())
    assert "contrasts" in res["gee"]["pass"]
    assert "terms" in res["glmm"]["pass"]
    assert len(res["mcnemar_pass"]) == 10
    assert sum(res["models_passing_per_target"].values()) == 200
    r = res["rates"]["pass"]["qwen25-coder-7b"]
    assert r["lo"] <= r["rate"] <= r["hi"]


def test_killed():
    assert rq1.killed({"outcome": "test_fail", "pytest_exit": 137})
    assert rq1.killed({"outcome": "test_fail", "pytest_exit": -9})
    assert not rq1.killed({"outcome": "test_fail", "pytest_exit": 1})
    assert not rq1.killed({"outcome": "pass", "pytest_exit": None})
