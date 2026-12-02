import numpy as np
import pandas as pd

from rg5.rq2 import permodel


def _tokens(n=120, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for c in range(n):
        model = ["a", "b"][c % 2]
        ip = int(c % 3 == 0)
        for role in ("error", "control"):
            e = role == "error"
            # model a has an MLP deficit, model b does not
            mlp = rng.normal((-2.0 if model == "a" else 0.0) if e else 0.0, 0.5)
            rows.append(
                {
                    "model": model,
                    "case": f"{model}:{c}",
                    "role": role,
                    "error": int(e),
                    "repo": f"r{c % 12}",
                    "in_prompt": ip,
                    "outcome": "runtime",
                    "replay_agrees": True,
                    "final_logprob": rng.normal(-1 if e else -0.3, 0.3),
                    "first_top1_frac": rng.uniform(0.4, 1.0),
                    "attn_late": rng.normal(0, 1),
                    "mlp_late": mlp,
                }
            )
    return pd.DataFrame(rows)


def test_pairs_and_breakdown():
    p = permodel.pairs(_tokens())
    assert len(p) == 120 and set(p.model) == {"a", "b"}
    rows = permodel.breakdown(p, n_boot=300)
    a = next(
        r for r in rows if r["model"] == "a" and r["subset"] == "all" and r["measure"] == "mlp_late"
    )
    b = next(
        r for r in rows if r["model"] == "b" and r["subset"] == "all" and r["measure"] == "mlp_late"
    )
    assert a["ci95"][1] < 0 and a["q"] < 0.05
    assert b["ci95"][0] < 0 < b["ci95"][1]
    assert any(r["subset"] == "in_prompt" for r in rows)
    md = permodel.summarise(
        {"all": {"breakdown": rows}, "replay_agrees": {"breakdown": rows}}, "test"
    )
    assert "| a |" in md


def test_pairs_drops_unpaired():
    df = _tokens(10)
    df = df[~((df.case == "a:0") & (df.role == "control"))]
    assert "a:0" not in set(permodel.pairs(df).case)
