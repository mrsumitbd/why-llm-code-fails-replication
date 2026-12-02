import numpy as np
import pandas as pd

from rg5.study import mechanism as mech


def test_source_class():
    assert mech.source_class({"in_prompt": 1, "attn_late": 2, "mlp_late": 1}) == "copy_wrong"
    assert mech.source_class({"in_prompt": 1, "attn_late": 0, "mlp_late": 1}) == "recall_over_ctx"
    assert mech.source_class({"in_prompt": 0, "attn_late": 0, "mlp_late": 1}) == "recall_absent"
    assert mech.source_class({"in_prompt": 0, "attn_late": 3, "mlp_late": 1}) == "compose_absent"


def test_bh():
    q = mech.bh([0.01, 0.04, 0.03, 0.5])
    assert abs(q[0] - 0.04) < 1e-12 and q[3] == 0.5
    assert all(a <= 1 for a in q)


def test_fleiss_perfect_agreement():
    assert mech.fleiss_kappa([[3, 0], [0, 3], [3, 0]]) == 1.0


def test_pipeline_synthetic():
    rng = np.random.default_rng(0)
    rows = []
    for c in range(200):
        model = ["a", "b"][c % 2]
        for role in ("error", "control"):
            e = role == "error"
            rows.append(
                {
                    "model": model,
                    "case": f"{model}:{c}",
                    "role": role,
                    "error": int(e),
                    "repo": f"r{c % 20}",
                    "target_id": f"t{c // 2}",
                    "track": "token",
                    "error_class": "name",
                    "exception": "AttributeError",
                    "outcome": "runtime:raised_in_generated",
                    "token_text": f"x{c}",
                    "in_prompt": int(rng.random() < 0.4),
                    "final_logprob": rng.normal(-1.0 if e else -0.3, 0.3),
                    "first_top1_frac": rng.uniform(0.6, 1.0) if e else rng.uniform(0.4, 0.9),
                    "attn_late": rng.normal(1, 1),
                    "mlp_late": rng.normal(2 if e else 1, 1),
                    "replay_agrees": True,
                }
            )
    d = mech.classes(pd.DataFrame(rows))
    eff = mech.error_effects(d)
    assert any(r.get("measure") == "final_logprob" and r.get("q", 1) < 0.05 for r in eff)
    cc = mech.class_contrasts(d)
    assert {r["class"] for r in cc} <= set(mech.SOURCE)
    sh = mech.shared(d, min_models=2)
    assert sh["targets"] > 0
    md = mech.summarise(d, eff, cc, sh)
    assert "Source class" in md


def test_attention_readout(tmp_path):
    import json

    rng = np.random.default_rng(1)
    rows, attn = [], []
    for c in range(120):
        model = ["a", "b"][c % 2]
        for role in ("error", "control"):
            e = role == "error"
            rows.append({"model": model, "case": f"{model}:{c // 2}", "role": role,
                         "error": int(e), "repo": f"r{c % 15}", "in_prompt": 1})  # fmt: skip
            em = rng.uniform(0.0, 0.2) if e else rng.uniform(0.2, 0.5)
            attn.append({"model": model, "case": c // 2, "role": role, "n_emitted_pos": 3,
                         "correct": "good" if e else "x",
                         "mass_emitted": [[em, em / 2]], "mass_prompt": [[0.5, 0.5]],
                         "mass_correct": [[em / 3, em / 4]] if e else None})  # fmt: skip
    for m in ("a", "b"):
        with (tmp_path / f"{m}.jsonl").open("w") as f:
            for r in attn:
                if r["model"] == m:
                    f.write(json.dumps(r) + "\n")
    at = mech.attn_rows(tmp_path)
    df = pd.DataFrame(rows)
    idx = [(r["model"], int(r["case"].split(":")[-1]), r["role"]) for r in rows]
    df = pd.concat([df, pd.DataFrame([at[k] for k in idx], index=df.index)], axis=1)
    out = mech.correct_vs_emitted(df)
    assert out["n"] == 120
    assert out["correct_minus_emitted_mean"]["mean_diff"] < 0
    assert out["error_correct_vs_control_own_mean"]["effect"] < 0
