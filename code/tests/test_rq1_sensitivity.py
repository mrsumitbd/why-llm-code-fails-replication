import json

import numpy as np
import pandas as pd

from rg5.rq1 import sensitivity as sens


def _data():
    rng = np.random.default_rng(0)
    tok, oc = [], []
    for c in range(240):
        model = ["a", "b"][c % 2]
        tid, repo = f"t{c // 2}", f"r{(c // 2) % 24}"
        for role in ("error", "control"):
            e = role == "error"
            tok.append(
                {
                    "model": model,
                    "case": f"{model}:{c}",
                    "role": role,
                    "error": int(e),
                    "repo": repo,
                    "target_id": tid,
                    "outcome": "runtime:raised_in_generated",
                    "in_prompt": int(rng.random() < 0.4),
                    "final_logprob": rng.normal(-1.0 if e else -0.3, 0.3),
                    "mlp_late": rng.normal(-1 if e else 1, 1),
                    "attn_emitted_max": rng.uniform(0, 1),
                    "attn_emitted_mean": rng.uniform(0, 1),
                    "attn_prompt_mean": rng.uniform(0, 1),
                    "attn_correct_max": rng.uniform(0, 0.3) if e else np.nan,
                    "attn_correct_mean": rng.uniform(0, 0.3) if e else np.nan,
                }
            )
        oc.append(
            {
                "model": model,
                "target_id": tid,
                "repo": repo,
                "outcome": "pass" if rng.random() < 0.5 else "wrong_behaviour",
            }
        )
    return pd.DataFrame(tok), pd.DataFrame(oc)


def test_load_exclude_formats(tmp_path):
    (tmp_path / "a.csv").write_text("target_id,split\nx,test\ny,dev\n")
    assert sens.load_exclude(tmp_path / "a.csv", "test") == {"x"}
    (tmp_path / "b.json").write_text(json.dumps({"targets": [{"target_id": "x", "split": "dev"}]}))
    assert sens.load_exclude(tmp_path / "b.json", "dev") == {"x"}
    (tmp_path / "c.json").write_text(json.dumps(["x", "y"]))
    assert sens.load_exclude(tmp_path / "c.json") == {"x", "y"}


def test_point_boot_combine(tmp_path):
    tok, oc = _data()
    tok.to_csv(tmp_path / "tokens.csv", index=False)
    oc.to_csv(tmp_path / "outcomes.csv", index=False)
    (tmp_path / "ex.csv").write_text("target_id,split\nt0,test\nt5,test\nzz,dev\n")
    common = [
        "--tokens",
        str(tmp_path / "tokens.csv"),
        "--outcomes",
        str(tmp_path / "outcomes.csv"),
        "--exclude",
        str(tmp_path / "ex.csv"),
        "--out",
        str(tmp_path / "o"),
    ]
    sens.main(["point", *common])
    pt = json.loads((tmp_path / "o/point.json").read_text())
    assert pt["full"]["n_targets"] == 120 and pt["excluded"]["n_targets"] == 118
    assert pt["excluded_rows"]["failing_tokens"] == 4
    assert pt["full"]["raw|runtime:raised_in_generated|mlp_late|not_in_prompt"] < 0
    for t in range(6):
        sens.main(["boot", *common, "--task", str(t), "--reps", "10"])
    sens.main(["combine", "--out", str(tmp_path / "o")])
    out = json.loads((tmp_path / "o/sensitivity.json").read_text())
    row = next(
        r
        for r in out["rows"]
        if r["stat"] == "raw|runtime:raised_in_generated|mlp_late|not_in_prompt"
    )
    lo, hi = row["diff_ci"]
    assert lo <= row["diff"] <= hi or abs(row["diff"]) < 0.2
    assert out["n_boot_ok"] == 60
