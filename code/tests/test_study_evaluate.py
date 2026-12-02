import json

from rg5.study.evaluate import generations


def test_generations_latest_per_key_and_partial_line(tmp_path):
    d = tmp_path / "qwen"
    d.mkdir()
    (d / "a.jsonl").write_text(
        json.dumps({"gen_key": "k1", "target_id": "t1", "v": 1})
        + "\n"
        + json.dumps({"gen_key": "k2", "target_id": "other"})
        + "\n"
    )
    (d / "b.jsonl").write_text(
        json.dumps({"gen_key": "k1", "target_id": "t1", "v": 2}) + "\n" + '{"gen_key": "k3", "tar'
    )
    gs = generations(tmp_path, {"t1"})
    assert [(g["gen_key"], g["v"]) for g in gs] == [("k1", 2)]
