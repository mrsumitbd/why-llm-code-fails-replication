import random

import numpy as np

from rg5.rq2.attention import items_from_cases, random_positions, reweight, windows


def test_reweight_knockout_renormalises():
    w = np.array([[0.1, 0.4, 0.2, 0.3]])
    out = reweight(w, [1], 0.0)
    assert out[0, 1] == 0
    assert np.isclose(out.sum(), 1.0)
    assert np.allclose(out[0, [0, 2, 3]], np.array([0.1, 0.2, 0.3]) / 0.6)
    assert np.isclose(w[0, 1], 0.4)  # input untouched


def test_reweight_steer_and_degenerate_row():
    w = np.array([[0.5, 0.5]])
    out = reweight(w, [0], 3.0)
    assert np.allclose(out, [[0.75, 0.25]])
    w = np.array([[0.0, 1.0]])
    assert np.allclose(reweight(w, [1], 0.0), w)  # nothing left: unchanged


def test_windows_cover_all_layers():
    w = windows(28)
    assert w["early"] + w["mid"] + w["late"] == w["all"] == list(range(28))


def test_random_positions_excludes_targets_and_sink():
    pos = random_positions(10, {3, 4}, 5, random.Random(0))
    assert len(pos) == 5 and not {0, 3, 4} & set(pos)
    assert len(random_positions(3, {1}, 5, random.Random(0))) == 1


def test_items_from_cases():
    span = {"gen_key": "g", "part": None, "char_start": 1, "char_end": 4}
    cases = [
        {
            "token_text": "close",
            "correct": "shutdown",
            **span,
            "control": {"token_text": ".run", **span},
        },
        {"token_text": "close", "correct": None, **span, "control": None},
        {"token_text": "(", "correct": "x", **span, "control": {"token_text": "+", **span}},
    ]
    items = items_from_cases(cases)
    assert [(i["case"], i["mode"], i["correct"]) for i in items] == [
        (0, "steer", "shutdown"),
        (0, "knockout", "run"),
    ]


def test_rowsink_resume(tmp_path):
    from rg5.rq2.attention import RowSink

    p = tmp_path / "m.jsonl"
    s = RowSink(p)
    s.append({"case": 0, "role": "error"})
    s.close()
    s = RowSink(p, resume=True)
    assert s.done("case", "role") == {(0, "error")}
    s.append({"case": 1, "role": "control"})
    s.close()
    assert len(p.read_text().splitlines()) == 2
    s = RowSink(p)  # no resume: overwrite
    s.close()
    assert p.read_text() == ""
