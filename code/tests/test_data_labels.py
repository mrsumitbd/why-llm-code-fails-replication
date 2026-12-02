import json

from rg5.data.labels import defined_in, lookalike_count, main, site_of

FILE = '''import os


class Store:
    def __init__(self):
        self.items = []

    def helper(self):
        return 1

    # <<< method `Store.add` goes here >>>
'''
GT = "def add(self, x):\n    self.items.append(x)\n    self.helpr()\n    return os.path.join('a', x)\n"


def test_reference_labels(tmp_path):
    src = tmp_path / "src" / "o__r"
    src.mkdir(parents=True)
    (src / "mod.py").write_text(FILE.replace("    # <<< method `Store.add` goes here >>>\n",
                                             "    " + GT.replace("\n", "\n    ").rstrip() + "\n"))
    t = {"target_id": "t1", "repo": "o/r", "file": "mod.py", "qualname": "Store.add",
         "kind": "method", "ground_truth": GT, "context": FILE}
    (tmp_path / "t.jsonl").write_text(json.dumps(t) + "\n")
    out = tmp_path / "labels.jsonl"
    main(["--targets", str(tmp_path / "t.jsonl"), "--src", str(tmp_path / "src"), "--out", str(out)])
    rows = {r["attr"]: r for r in map(json.loads, out.open())}
    assert rows["items"]["label"] == 1 and rows["items"]["site"] == "same_file"
    assert rows["items"]["in_prompt"] is True
    assert "helpr" not in rows  # "missing" on working reference code = a rule blind spot
    stats = json.loads(out.with_suffix(".stats.json").read_text())
    assert stats["false_missing"] == 1 and stats["decidable"] == len(rows) + 1
    assert rows["path"]["base_kind"] == "stdlib" and rows["path"]["label"] == 1


def test_helpers():
    assert defined_in("x = 1\nclass Foo:\n    pass\n", "Foo")
    assert defined_in("    self.items = []\n", "items")
    assert not defined_in("if items == 3:\n    pass\n", "items")
    assert lookalike_count({"helper", "helpers", "zzz"}, "helper") == 1


def test_site_and_lookalikes_on_rows(tmp_path):
    t = {"context": FILE, "ground_truth": GT}
    assert site_of(t, {"label": 1, "base_kind": "self", "attr": "helper"}) == "same_file"
    assert site_of(t, {"label": 1, "base_kind": "self", "attr": "inherited"}) == "other_file"
    assert site_of(t, {"label": 0, "base_kind": "self", "attr": "x"}) == "absent"


def test_tar_wins_over_empty_dir(tmp_path):
    import tarfile

    from rg5.data.labels import repo_root

    (tmp_path / "src" / "o__r").mkdir(parents=True)  # empty mount point, as on Narval
    stage = tmp_path / "stage" / "o__r"
    stage.mkdir(parents=True)
    (stage / "mod.py").write_text("x = 1\n")
    with tarfile.open(tmp_path / "src" / "o__r.tar", "w") as tf:
        tf.add(stage, arcname="o__r")
    root = repo_root(tmp_path / "src", "o/r", tmp_path / "x")
    assert (root / "mod.py").exists()
