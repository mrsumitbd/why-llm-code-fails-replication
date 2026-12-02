import json

from rg5.rq2 import report


def test_cluster_ci_basic():
    r = report.cluster_ci([1.0, 1.0, 3.0, float("nan")], ["a", "a", "b", "b"], n_boot=200)
    assert r["n"] == 3 and r["repos"] == 2
    assert abs(r["mean"] - 5 / 3) < 1e-3
    assert r["ci95"][0] <= r["mean"] <= r["ci95"][1]
    assert report.cluster_ci([], [])["n"] == 0


def _w(p, rows):
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))


def test_attention_summary(tmp_path):
    cases = [{"gen_key": f"g{i}", "target_id": f"t{i % 2}"} for i in range(4)]
    _w(tmp_path / "cases.jsonl", cases)
    _w(
        tmp_path / "targets.jsonl",
        [{"target_id": "t0", "repo": "o/a"}, {"target_id": "t1", "repo": "o/b"}],
    )
    rows_dir = tmp_path / "rows"
    rows_dir.mkdir()
    rows = [{"case": i, "mode": "knockout", "gen_key": f"g{i}", "base_top1_good": True,
             "effects": {"late@0": {"delta": -2.0, "delta_random": -0.5 if i else None, "top1_good": i % 2 == 0}}}
            for i in range(4)]  # fmt: skip
    _w(rows_dir / "qwen.jsonl", rows)
    out = tmp_path / "s.json"
    report.main(["attention", "--rows", str(rows_dir), "--cases", str(tmp_path / "cases.jsonl"),
                 "--targets", str(tmp_path / "targets.jsonl"), "--out", str(out)])  # fmt: skip
    s = json.loads(out.read_text())["qwen"]["knockout"]
    assert s["n"] == 4 and s["base_top1_good"] == 1.0
    e = s["late@0"]
    assert e["delta"]["mean"] == -2.0 and e["delta"]["repos"] == 2
    assert e["delta_minus_random"]["n"] == 3 and e["delta_minus_random"]["mean"] == -1.5
    assert e["top1_good"] == 0.5


def test_patching_summary(tmp_path):
    L = 4
    rows = []
    for i in range(3):
        rows.append({"case": i, "gen_key": f"g{i}", "repo": f"o/{i % 2}", "correct_in_prompt": i == 0,
                     "clean_top1_is_correct": True,
                     "recovery": {"resid": [0.0, 0.2, 0.6, 1.0], "attn": [0.1] * L, "mlp": [0.0] * L,
                                  "head": [[0.0, 0.0], [0.0, 0.0], [0.3, 0.0], [0.0, 0.1]]},
                     "hint_knockout_remaining": {"late": 0.4, "all": 0.1}})  # fmt: skip
    rows.append({"case": 3, "gen_key": "g3", "repo": "o/1", "correct_in_prompt": False,
                 "clean_top1_is_correct": False})  # fmt: skip
    d = tmp_path / "rows"
    d.mkdir()
    _w(d / "qwen.jsonl", rows)
    _w(d / "counterfactuals.jsonl", [{"x": 1}])
    out = tmp_path / "p.json"
    report.main(["patching", "--rows", str(d), "--out", str(out), "--top", "2"])
    s = json.loads(out.read_text())
    assert list(s) == ["qwen"]
    q = s["qwen"]
    assert q["cases"] == 4 and q["helps"] == 3 and q["clean_top1_correct"] == 3
    assert q["resid_crosses_half_at"] == 2 and q["n_layers"] == L
    assert (q["top_heads"][0]["layer"], q["top_heads"][0]["head"]) == (2, 0)
    assert q["hint_knockout_remaining"]["late"]["mean"] == 0.4
    assert q["by_correct_in_prompt"]["in_prompt"]["n"] == 1
