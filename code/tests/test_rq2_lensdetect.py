import numpy as np

from rg5.rq1 import early
from rg5.rq2 import lensdetect


def _np_fit_predict(Xtr, ytr, Xte, l2=1.0):
    """Least-squares stand-in for the torch logistic fit (ranking only matters for AUROC)."""
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    A = np.c_[(Xtr - mu) / sd, np.ones(len(Xtr))]
    w = np.linalg.lstsq(A, ytr - 0.5, rcond=None)[0]
    return np.c_[(Xte - mu) / sd, np.ones(len(Xte))] @ w


def _row(rng, err, case, n=8):
    # errors: same final confidence distribution, but settle later in the tuned lens
    settle = rng.integers(5, 8) if err else rng.integers(1, 4)
    ranks = [0 if i >= settle else int(rng.integers(1, 50)) for i in range(n)]
    lps = [-0.1 if i >= settle else -3.0 for i in range(n)]
    return {
        "case": case,
        "role": "error" if err else "control",
        "n_layers": n,
        "final_logprob": float(rng.normal(-0.5, 0.3)),
        "replay_agrees": True,
        "tuned_first_top1_layer": settle,
        "tuned_rank": ranks,
        "tuned_logprob": lps,
        "logit_first_top1_layer": n - 1,
        "logit_rank": [5] * (n - 1) + [0],
        "logit_logprob": [-2.0] * (n - 1) + [-0.5],
    }


def _data(seed, n=120):
    rng = np.random.default_rng(seed)
    rows, cases = [], []
    for k in range(n):
        cases.append({"repo": f"r{k % 15}", "error_class": ["name", "call"][k % 2]})
        rows += [_row(rng, True, k), _row(rng, False, k)]
    return rows, cases


def test_lensdetect_finds_trajectory_signal(monkeypatch):
    monkeypatch.setattr(early, "fit_predict", _np_fit_predict)
    rows, cases = _data(0)
    ex = lensdetect.examples(rows, cases)
    assert len(ex) == 240 and sum(e["y"] for e in ex) == 120
    rrows, rcases = _data(1, 60)
    res = lensdetect.evaluate(ex, lensdetect.examples(rrows, rcases), n_boot=100)
    assert res["auroc"]["conf"] < 0.65
    assert res["auroc"]["conf+tuned"] > 0.9
    assert res["gain_over_conf"]["conf+tuned"]["ci95"][0] > 0
    assert res["transfer"]["auroc"]["conf+tuned"] > 0.9
    assert set(res["by_error_class"]) == {"name", "call"}
    assert "| m |" in lensdetect.summarise({"m": res})


def test_trajectory_missing_logit_lens():
    r = _row(np.random.default_rng(0), True, 0)
    r["logit_rank"] = None
    assert lensdetect.features(r, "conf+logit") is None
    assert len(lensdetect.features(r, "conf+tuned")) == 1 + 3 + 2 * len(lensdetect.QUANTILES)
