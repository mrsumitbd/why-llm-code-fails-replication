import json

import numpy as np

from rg5.rq1.early import group_folds
from rg5.rq2 import ablate


def test_first_occurrences():
    meta = [{"gen_key": "a", "attr": "x", "token_index": 5},
            {"gen_key": "a", "attr": "x", "token_index": 2},
            {"gen_key": "a", "attr": "y", "token_index": 9},
            {"gen_key": "b", "attr": "x", "token_index": 1}]  # fmt: skip
    assert ablate.first_occurrences(meta) == [1, 2, 3]


def test_fit_directions_recovers_axis():
    rng = np.random.default_rng(0)
    n, d = 400, 16
    y = (rng.random(n) < 0.3).astype(float)
    X = rng.standard_normal((n, d))
    X[:, 3] += 3 * y
    groups = [f"r{i % 20}" for i in range(n)]
    fit = ablate.fit_directions(X, y, group_folds(groups), n_random=2)
    assert fit["heldout_auroc"] > 0.95
    assert all(abs(D[3]) > 0.9 for D in fit["D"])
    assert fit["R"].shape == (2, d) and np.allclose(np.linalg.norm(fit["R"], axis=1), 1)
    assert all(g > 2 for g in fit["gap"])


def test_apply_edit():
    d = np.array([1.0, 0.0, 0.0])
    x = np.array([2.0, 5.0, -1.0])
    assert np.allclose(ablate.apply_edit(x, "mean_ablate", d, 0.5, 0, 0), [0.5, 5, -1])
    assert np.allclose(ablate.apply_edit(x, "abliterate", d, 0.5, 0, 0), [0, 5, -1])
    assert np.allclose(ablate.apply_edit(x, "shift", d, 0, 1.5, -2), [-1, 5, -1])
    assert [e[0] for e in ablate.edits()][:3] == ["mean_ablate", "abliterate", "to_missing@1"]
    names = [e[0] for e in ablate.edits((0.5, 1.5))]
    assert "to_missing@0.5" in names and "to_existing@1.5" in names and len(names) == 6


def test_resolve_parts(tmp_path):
    labels = tmp_path / "labels.jsonl"
    rows = [{"model": "m", "gen_key": "g", "part": 0, "attr": "x", "char_start": 3},
            {"model": "m", "gen_key": "g", "part": 1, "attr": "x", "char_start": 3},
            {"model": "m", "gen_key": "h", "part": None, "attr": "y", "char_start": 7},
            {"model": "other", "gen_key": "h", "part": None, "attr": "y", "char_start": 7}]  # fmt: skip
    labels.write_text("".join(json.dumps(r) + "\n" for r in rows))
    gens = {"g": {"parts": [{"token_ids": [1, 2]}, {"token_ids": [3]}]}, "h": {"token_ids": [4]}}
    # every token decodes to 2 characters; char 3 -> token 1, char 7 -> token 3
    lengths = lambda ids: [2 * (i + 1) for i in range(4)]
    out = ablate.resolve_parts(labels, "m", {("g", "x"), ("h", "y")}, gens, lengths)
    assert out[("g", "x", 1)] == [0, 1]  # same token index in two parts: ambiguous
    assert out[("h", "y", 3)] == [None]
    assert ablate.resolve_parts(labels, "m", {("g", "x")}, gens, lengths).keys() == {("g", "x", 1)}


def test_token_at_matches_char_to_token():
    class Tok:
        def decode(self, ids, skip_special_tokens=True):
            return "".join(["ab", " c", "def"][i] for i in ids)

    from rg5.rq1.replay import char_to_token

    ids = [0, 1, 2]
    lens = ablate.prefix_lengths(Tok(), ids)
    for c in range(8):
        assert ablate.token_at(lens, c) == char_to_token(Tok(), ids, c)


def test_report(tmp_path):
    d = tmp_path / "rows"
    d.mkdir()
    eff = {
        "to_missing@1": {
            "dlogp": -1.0,
            "top1": False,
            "kl": 0.2,
            "dlogp_random": -0.1,
            "kl_random": 0.01,
        }
    }
    rows = [{"target_id": f"t{i}", "repo": f"r{i % 3}", "label": i % 2, "base_top1": True,
             "effects": eff} for i in range(6)]  # fmt: skip
    (d / "m.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    tg = tmp_path / "targets_test.jsonl"
    tg.write_text("".join(json.dumps({"target_id": f"t{i}"}) + "\n" for i in range(6)))
    out = tmp_path / "s.json"
    ablate.main(["report", "--rows", str(d), "--targets", str(tg), "--out", str(out)])
    s = json.loads(out.read_text())["m"]
    assert s["all"]["missing"]["n"] == 3 and s["test"]["existing"]["n"] == 3
    e = s["all"]["missing"]["to_missing@1"]
    assert abs(e["dlogp_minus_random"]["mean"] + 0.9) < 1e-6 and e["top1"] == 0.0
