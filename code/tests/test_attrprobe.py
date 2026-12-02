import json
from pathlib import Path

from rg5.rq1 import attrprobe
from rg5.rq1.attrprobe import RepoIndex, label_target

BASE = """
import os
import json as js
from pkg import util


class Base:
    LIMIT = 3

    def helper(self):
        self.cache = {}


class Ext(SomethingExternal):
    pass


class Store(Base):
    def __init__(self):
        self.items = []

    def add(self, x):
        pass
"""


def _repo(tmp: Path) -> RepoIndex:
    (tmp / "pkg").mkdir()
    (tmp / "pkg" / "__init__.py").write_text("")
    (tmp / "pkg" / "util.py").write_text("def slugify(s):\n    return s\nVERSION = 1\n")
    (tmp / "mod.py").write_text(BASE)
    return RepoIndex(tmp)


def _labels(tmp, qualname, code):
    t = {"file": "mod.py", "qualname": qualname}
    return {(r["attr"]): (r["base_kind"], r["label"]) for r in label_target(_repo(tmp), t, code)}


def test_self_attributes_through_repo_base(tmp_path):
    code = (
        "def add(self, x):\n    self.items.append(x)\n    self.cache.clear()\n"
        "    self.LIMIT\n    self.missing_one()\n"
    )
    got = _labels(tmp_path, "Store.add", code)
    assert got["items"] == ("self", 1)
    assert got["cache"] == ("self", 1)  # assigned in a base-class method
    assert got["LIMIT"] == ("self", 1)
    assert got["missing_one"] == ("self", 0)
    assert got["append"][1] is None  # list attribute on an untyped value: unknown


def test_modules_and_external_bases(tmp_path):
    got = _labels(tmp_path, "f", "def f():\n    os.path\n    os.nope\n    util.slugify\n"
                  "    util.nothere\n    js.loads\n")  # fmt: skip
    assert got["path"] == ("stdlib", 1) and got["nope"] == ("stdlib", 0)
    assert got["slugify"] == ("repo_module", 1) and got["nothere"] == ("repo_module", 0)
    assert got["loads"] == ("stdlib", 1)


def test_unknown_when_base_is_external(tmp_path):
    (tmp_path / "x").mkdir()
    got = _labels(tmp_path, "Ext.go", "def go(self):\n    self.anything\n")
    assert got["anything"] == ("self", None)


def test_stdlib_submodule_needs_import(tmp_path):
    from rg5.rq1.attrprobe import RepoIndex, label_target

    (tmp_path / "m.py").write_text("import urllib.request\nimport json\n\ndef f():\n    pass\n")
    idx = RepoIndex(tmp_path)
    t = {"file": "m.py", "qualname": "f"}
    code = (
        "def f():\n    urllib.request.urlopen('x')\n    urllib.error.URLError\n    json.dumps({})\n"
    )
    labs = {(r["attr"]): r["label"] for r in label_target(idx, t, code)}
    assert labs["request"] == 1  # imported in the file
    assert labs["error"] is None  # submodule not imported here: undecidable, not missing
    assert labs["dumps"] == 1


def test_realign_carries_states(tmp_path):
    import numpy as np

    old = [
        {
            "model": "m",
            "gen_key": "g1",
            "part": None,
            "line_index": 0,
            "col_start": c,
            "attr": a,
            "base_kind": "stdlib",
            "label": 1,
        }
        for c, a in ((4, "x"), (9, "y"), (14, "z"))
    ]
    old.append(
        {
            "model": "m",
            "gen_key": "g2",
            "part": None,
            "line_index": 1,
            "col_start": 2,
            "attr": "w",
            "base_kind": "self",
            "label": 0,
        }
    )
    # capture skipped g1/y (token not found)
    meta = [
        {
            "gen_key": r["gen_key"],
            "attr": r["attr"],
            "base_kind": r["base_kind"],
            "label": r["label"],
            "repo": "r",
            "target_id": "t",
        }
        for r in old
        if r["attr"] != "y"
    ]
    X = np.arange(len(meta) * 2 * 3, dtype=np.float16).reshape(len(meta), 2, 3)
    d = tmp_path / "old"
    d.mkdir()
    np.save(d / "m_attr.npy", X)
    (d / "m_attr.jsonl").write_text("".join(json.dumps(m) + "\n" for m in meta))
    (tmp_path / "old.jsonl").write_text("".join(json.dumps(r) + "\n" for r in old))
    new = [old[0], old[3] | {"label": 1}, old[1] | {"col_start": 30, "attr": "v"}]  # z dropped
    (tmp_path / "new.jsonl").write_text("".join(json.dumps(r) + "\n" for r in new))
    attrprobe.main(
        [
            "realign",
            "--model",
            "m",
            "--old-labels",
            str(tmp_path / "old.jsonl"),
            "--labels",
            str(tmp_path / "new.jsonl"),
            "--old-dir",
            str(d),
            "--out",
            str(tmp_path / "new"),
        ]
    )
    Y = np.load(tmp_path / "new" / "m_attr.npy")
    got = [json.loads(ln) for ln in (tmp_path / "new" / "m_attr.jsonl").open()]
    assert [m["attr"] for m in got] == ["x", "w"] and got[1]["label"] == 1
    assert (Y == X[[0, 2]]).all()
    unc = (tmp_path / "new" / "m_attr_uncaptured.jsonl").read_text().splitlines()
    assert len(unc) == 1 and json.loads(unc[0])["attr"] == "v"
