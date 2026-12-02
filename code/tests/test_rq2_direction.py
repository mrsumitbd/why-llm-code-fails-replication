import json

import numpy as np

from rg5.rq1 import early
from rg5.rq2 import direction
from rg5.rq2.shared import MODELS


def _fake_fit(Xtr, ytr, Xte, l2=1.0):  # ridge regression stands in for torch logistic
    Xtr, Xte = np.asarray(Xtr, float), np.asarray(Xte, float)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    A, B = (Xtr - mu) / sd, (Xte - mu) / sd
    w = np.linalg.solve(A.T @ A + l2 * np.eye(A.shape[1]), A.T @ (ytr - ytr.mean()))
    return B @ w


def test_linear_cka_bounds():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(50, 8))
    assert np.isclose(direction.linear_cka(X, X), 1.0)
    assert np.isclose(
        direction.linear_cka(X, 3 * X @ np.linalg.qr(rng.normal(size=(8, 8)))[0]), 1.0
    )
    assert direction.linear_cka(X, rng.normal(size=(50, 8))) < 0.5


def test_target_features():
    t = {
        "granularity": "class",
        "n_lines": 9,
        "deps": ["foo", "bar"],
        "context": "x = foo()",
        "has_docstring": True,
        "covering_tests": ["a", "b", "c"],
    }
    f = direction.target_features(t, 99)
    assert f[0] == 1 and f[2] == 2 and f[3] == 0.5 and f[4] == 1 and f[6] == 3


def test_run_end_to_end(tmp_path, monkeypatch):
    monkeypatch.setattr(early, "fit_predict", _fake_fit)
    rng = np.random.default_rng(1)
    n, L, d = 100, 2, 4
    tids = [f"t{i}" for i in range(n)]
    diff = rng.normal(size=n)
    for m in MODELS:
        y = (diff + 0.3 * rng.normal(size=n)) > 0
        X = rng.normal(size=(n, 3, L, d)).astype(np.float32)
        X[:, 0, :, 0] += diff[:, None]
        np.save(tmp_path / f"{m}_early.npy", X)
        with (tmp_path / f"{m}_early.jsonl").open("w") as f:
            for i, t in enumerate(tids):
                f.write(
                    json.dumps(
                        {
                            "target_id": t,
                            "repo": f"r{i % 12}",
                            "outcome": "pass" if y[i] else "fail",
                            "prompt_tokens": 100 + i,
                            "truncated": False,
                        }
                    )
                    + "\n"
                )
    tf = tmp_path / "targets_test.jsonl"
    tf.write_text(
        "".join(
            json.dumps(
                {
                    "target_id": t,
                    "granularity": "function",
                    "n_lines": 3 + i % 5,
                    "deps": ["a"] if i % 2 else [],
                    "context": "a",
                    "has_docstring": i % 3 == 0,
                    "covering_tests": ["x"],
                }
            )
            + "\n"
            for i, t in enumerate(tids)
        )
    )
    direction.main(
        [
            "--out",
            str(tmp_path),
            "--targets",
            str(tf),
            "--layer-step",
            "1",
            "--l2-grid",
            "1,10",
            "--alpha",
            "10",
        ]
    )
    out = json.loads((tmp_path / "direction.json").read_text())
    assert out["n"] == n and len(out["cka"]) == 10
    assert min(out["score_spearman"].values()) > 0.15
    assert set(out["tracks"]) == set(MODELS)
