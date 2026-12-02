import json

import numpy as np

from rg5.rq2 import sensitivity as sens


def test_drop_diff_detects_shift():
    rng = np.random.default_rng(0)
    v = list(rng.normal(0, 1, 200)) + [10.0] * 10
    g = [f"r{i % 20}" for i in range(200)] + ["mem"] * 10
    keep = [True] * 200 + [False] * 10
    d = sens.drop_diff(v, g, keep, n_boot=300)
    assert d["n_dropped"] == 10 and d["diff"] > 0.3
    assert d["diff_ci95"][1] > d["diff_ci95"][0] >= 0
    same = sens.drop_diff(v[:200], g[:200], [True] * 200, n_boot=100)
    assert same["diff"] == 0 and same["diff_ci95"] == [0.0, 0.0]


def _write(tmp, name, rows):
    p = tmp / name
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return p


def test_filter_and_sections(tmp_path):
    excl = tmp_path / "mem.csv"
    excl.write_text("target_id,split\nT1,test\n")
    rows = tmp_path / "abl"
    rows.mkdir()
    abl = [
        {
            "gen_key": f"g{i}",
            "repo": f"r{i % 5}",
            "target_id": "T1" if i < 4 else f"T{i}",
            "label": i % 2,
            "effects": {"to_missing@2": {"dlogp": -1.0 if i >= 4 else -5.0}},
        }
        for i in range(40)
    ]
    _write(rows, "m.jsonl", abl)
    out = tmp_path / "abl_nomem"
    sens.main(["filter", "--exclude", str(excl), "--src", str(rows), "--out", str(out)])
    assert sum(1 for _ in (out / "m.jsonl").open()) == 36
    res = sens.ablate_section(rows, {"T1"}, 200)
    ex = res["m"]["existing"]["to_missing@2"]
    assert ex["n_dropped"] == 2 and ex["diff"] < 0

    # lens rows keyed by per-model case index
    cases = _write(
        tmp_path,
        "cases.jsonl",
        [
            {"model": "m", "repo": f"r{k % 4}", "target_id": "T1" if k < 3 else f"T{k}"}
            for k in range(30)
        ],
    )
    lens = tmp_path / "lens"
    lens.mkdir()
    lr = []
    for k in range(30):
        for role, first in (("error", 6), ("control", 3)):
            lr.append(
                {
                    "case": k,
                    "role": role,
                    "n_layers": 8,
                    "tuned_first_top1_layer": first,
                    "logit_first_top1_layer": 7,
                    "tuned_rank": None,
                    "tuned_logprob": None,
                    "logit_rank": None,
                    "logit_logprob": None,
                }
            )
    _write(lens, "m.jsonl", lr)
    ls = sens.lens_section(lens, cases, {"T1"}, 100)
    st = ls["m"]["tuned/stable_top1"]
    assert st["n_dropped"] == 3 and abs(st["kept"] - 3 / 8) < 1e-9
    assert "tuned/stable_top1" in sens.render({"split": "test", "lens": ls})


def test_filter_csv(tmp_path):
    excl = tmp_path / "mem.csv"
    excl.write_text("target_id\nA\n")
    src = tmp_path / "tokens.csv"
    src.write_text("target_id,x\nA,1\nB,2\nB,3\n")
    sens.main(["filter", "--exclude", str(excl), "--src", str(src), "--out", str(tmp_path / "o")])
    assert (tmp_path / "o" / "tokens.csv").read_text().count("\n") == 3
