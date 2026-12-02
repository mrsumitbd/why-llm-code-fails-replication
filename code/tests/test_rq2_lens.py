import json

from rg5.rq2 import lens


def test_first_stable_top1_and_depth():
    assert lens.first_stable_top1([3, 0, 2, 0, 0]) == 3
    assert lens.first_stable_top1([0, 0, 0]) == 0
    assert lens.first_stable_top1([0, 0, 1]) is None
    assert lens.depth(None, 4) == 1.0 and lens.depth(2, 4) == 0.5


def test_windows_and_repos(tmp_path):
    class Tok:
        def __call__(self, text, add_special_tokens=False):
            return type("E", (), {"input_ids": list(range(len(text)))})()

    w = lens.windows(Tok(), ["abcd", "efghij"], seq=5, limit=10)
    assert [len(x) for x in w] == [5, 5] and len(w) == 2  # 6 + 8 = 14 tokens -> 2 windows
    p = tmp_path / "repos.csv"
    p.write_text("full_name,split\na/b,train\nc/d,test\ne/f,train\n")
    assert lens.train_repos(p) == ["a__b", "e__f"]


def test_report(tmp_path):
    cases = tmp_path / "cases.jsonl"
    cases.write_text("".join(json.dumps({"model": "m", "repo": f"r{i % 2}", "error_class": "name"}) + "\n"
                             for i in range(12)))  # fmt: skip
    d = tmp_path / "rows"
    d.mkdir()
    rows = []
    for i in range(12):
        for role, tuned, logit in (("error", 6, 8), ("control", 4, 7)):
            rows.append({"case": i, "role": role, "replay_agrees": True, "n_layers": 8,
                         "tuned_first_top1_layer": tuned, "logit_first_top1_layer": logit,
                         "tuned_rank": [1] * (tuned - 2) + [0] * (10 - tuned),
                         "tuned_logprob": [-1.0] * 8})  # fmt: skip
    (d / "m.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    out = tmp_path / "s.json"
    lens.main(["report", "--rows", str(d), "--cases", str(cases), "--out", str(out)])
    s = json.loads(out.read_text())["m"]
    assert s["all"]["n"] == 12
    assert s["all"]["tuned"]["stable_top1"]["error_minus_control"]["mean"] == 0.25
    assert s["all"]["logit"]["stable_top1"]["error_minus_control"]["mean"] == 0.125
    assert s["all"]["tuned_lead_over_logit_stable_top1"] == round((0.25 + 0.375) / 2, 4)
    assert s["all"]["tuned"]["first_top1"]["error_depth"]["mean"] == 0.5  # first rank 0 at layer 4 of 8
    assert "first_top1" not in s["all"]["logit"]  # old rows without logit ranks
    assert s["by_error_class"]["name"]["n"] == 12
