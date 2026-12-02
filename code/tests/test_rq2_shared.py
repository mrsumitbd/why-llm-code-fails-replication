import json

import numpy as np

from rg5.rq1 import early
from rg5.rq2 import shared


def test_subsets():
    y = np.array([1, 0, 1, 0, 1, 0])
    k = np.array([4, 0, 0, 4, 2, 3])
    s = shared.subsets(y, k)
    assert s["split"].tolist() == [False, False, True, True, True, True]
    assert s["against"].tolist() == [False, False, True, True, False, True]


def _fake_fit(Xtr, ytr, Xte, l2=1.0):  # ridge regression stands in for torch logistic
    Xtr, Xte = np.asarray(Xtr, float), np.asarray(Xte, float)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    A, B = (Xtr - mu) / sd, (Xte - mu) / sd
    w = np.linalg.solve(A.T @ A + l2 * np.eye(A.shape[1]), A.T @ (ytr - ytr.mean()))
    return B @ w


def test_run_end_to_end(tmp_path, monkeypatch):
    monkeypatch.setattr(early, "fit_predict", _fake_fit)
    rng = np.random.default_rng(0)
    n, L, d = 120, 3, 4
    tids = [f"t{i}" for i in range(n)]
    diff = rng.normal(size=n)
    for j, m in enumerate(shared.MODELS):
        own = rng.normal(size=n)
        y = (diff + 0.5 * own + 0.3 * rng.normal(size=n)) > 0
        X = rng.normal(size=(n, 3, L, d)).astype(np.float32)
        X[:, 0, :, 0] += diff[:, None]
        X[:, 0, :, 1] += own[:, None]
        np.save(tmp_path / f"{m}_early.npy", X)
        with (tmp_path / f"{m}_early.jsonl").open("w") as f:
            for i, t in enumerate(tids):
                f.write(
                    json.dumps(
                        {
                            "target_id": t,
                            "repo": f"r{i % 15}",
                            "outcome": "pass" if y[i] else "fail",
                            "granularity": "function",
                            "n_deps": 1,
                            "has_docstring": True,
                            "prompt_tokens": 100,
                            "truncated": False,
                        }
                    )
                    + "\n"
                )
    tf = tmp_path / "targets_test.jsonl"
    tf.write_text("".join(json.dumps({"target_id": t}) + "\n" for t in tids[:90]))
    df = tmp_path / "targets_dev.jsonl"
    df.write_text("".join(json.dumps({"target_id": t}) + "\n" for t in tids[90:]))
    shared.main(
        [
            "--model",
            shared.MODELS[0],
            "--out",
            str(tmp_path),
            "--targets",
            str(tf),
            str(df),
            "--layer-step",
            "1",
            "--l2-grid",
            "1,10",
        ]
    )
    out = json.loads((tmp_path / f"{shared.MODELS[0]}_shared.json").read_text())
    assert out["n"] == n
    assert set(out["subsets"]) == {"pooled", "test", "dev"}
    assert out["subsets"]["pooled"]["all"]["own_auroc"] > 0.6
    assert set(out["subsets"]["pooled"]["all"]["others"]) == set(shared.MODELS[1:])
