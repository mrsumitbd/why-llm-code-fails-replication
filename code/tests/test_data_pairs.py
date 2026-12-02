import json

from rg5.data.pairs import (
    RepoIndex,
    diff_ok,
    distractor_edit,
    edit_distance,
    find_definition,
    fresh_name,
    lookalike,
    main,
    pairs_for_target,
    remove_edit,
    rename_in_source,
    rename_test_id,
    renamed_repo,
)

CONTEXT = '''import os


def load_rows(path):
    """Read rows."""
    with open(path) as f:
        return f.read().splitlines()


class Store:
    def __init__(self, root):
        self.root = root

    def _full_path(self, name):
        return os.path.join(self.root, name)

    # <<< method `Store.read` goes here >>>

    def size(self):
        return len(load_rows(self.root))
'''

TARGET = {
    "target_id": "t1", "repo": "o/r", "file": "pkg/store.py", "qualname": "Store.read",
    "kind": "method", "granularity": "function", "start_line": 16, "end_line": 18,
    "indent": "    ", "deps": ["load_rows", "self._full_path"],
    "covering_tests": ["tests/test_store.py::test_read", "tests/test_store.py::test_load_rows"],
    "skeleton": "def read(self, name):\n    \"\"\"Rows of a file.\"\"\"\n",
    "ground_truth": "def read(self, name):\n    \"\"\"Rows of a file.\"\"\"\n"
                    "    return load_rows(self._full_path(name))\n",
    "context": CONTEXT,
}  # fmt: skip


def test_rename_in_source_skips_strings_and_comments():
    src = 'x = load_rows(p)  # load_rows here\ny = "load_rows"\nobj.load_rows()\n'
    out, n = rename_in_source(src, "load_rows", "amber_cedar")
    assert n == 2
    assert out == 'x = amber_cedar(p)  # load_rows here\ny = "load_rows"\nobj.amber_cedar()\n'


def test_rename_test_id_keeps_path_and_params():
    assert rename_test_id("tests/load_rows.py::T::load_rows[a-1]", "load_rows", "x_y") == \
        "tests/load_rows.py::T::x_y[a-1]"  # fmt: skip
    assert rename_test_id("tests/t.py::test_load_rows", "load_rows", "x") == \
        "tests/t.py::test_load_rows"  # fmt: skip


def test_names():
    taken = {"load_rows", "load_row"}
    new = lookalike("load_rows", taken)
    assert new not in taken and 1 <= edit_distance(new, "load_rows") <= 2
    f = fresh_name("_full_path", taken, "seed")
    assert f.startswith("_") and f.islower() and f not in taken
    assert fresh_name("_full_path", taken, "seed") == f  # deterministic
    assert fresh_name("Store", set(), "s")[0].isupper()


def test_find_definition_module_and_method():
    s, _e, name = find_definition(CONTEXT, TARGET, "load_rows")
    assert name == "load_rows" and CONTEXT.splitlines()[s].startswith("def load_rows")
    s, _e, name = find_definition(CONTEXT, TARGET, "self._full_path")
    assert name == "_full_path" and "def _full_path" in CONTEXT.splitlines()[s]
    assert find_definition(CONTEXT, TARGET, "self.root") is None  # attribute, not a def


def test_edits_change_only_their_span():
    s, e, name = find_definition(CONTEXT, TARGET, "load_rows")
    rm = remove_edit(CONTEXT, (s, e))
    assert "def load_rows" not in rm and diff_ok(CONTEXT, rm, "remove", name, None, (s, e))
    d = distractor_edit(CONTEXT, (s, e), name, "load_row")
    assert d.count("def load_rows(") == 1 and d.count("def load_row(") == 1
    assert diff_ok(CONTEXT, d, "distractor", name, "load_row", (s, e))
    rn, _ = rename_in_source(CONTEXT, name, "amber_cedar")
    assert diff_ok(CONTEXT, rn, "rename", name, "amber_cedar", (s, e))
    assert not diff_ok(CONTEXT, rn.replace("os.path", "os.paths"), "rename", name,
                       "amber_cedar", (s, e))  # fmt: skip


def test_pairs_for_target_triplet():
    index = RepoIndex({"pkg/store.py": CONTEXT, "tests/test_store.py": "def test_read(): pass\n"})
    ps = pairs_for_target(TARGET, index, per_target=1)
    edits = {p["edit"] for p in ps}
    assert edits == {"remove", "rename", "distractor"}
    assert len({p["name"] for p in ps}) == 1  # one name, matched triplet
    assert all(p["diff_ok"] and p["pair_of"] == "t1" for p in ps)
    rn = next(p for p in ps if p["edit"] == "rename")
    assert rn["new_name"] in rn["ground_truth"] and rn["name"] not in rn["ground_truth"].split("(")
    assert rn["answer_name"] == rn["new_name"]
    rm = next(p for p in ps if p["edit"] == "remove")
    assert rm["answer_in_prompt"] is False and rm["ground_truth"] == TARGET["ground_truth"]


def test_no_rename_for_names_used_in_strings():
    index = RepoIndex({"pkg/store.py": CONTEXT, "pkg/reg.py": 'f = getattr(m, "load_rows")\n'
                       'g = getattr(s, "_full_path")\n'})  # fmt: skip
    ps = pairs_for_target(TARGET, index, per_target=2)
    assert ps and all(p["edit"] != "rename" for p in ps)


def test_renamed_repo_restores_files(tmp_path):
    f = tmp_path / "a.py"
    f.write_text("def load_rows():\n    return 1\n")
    (tmp_path / "b.txt").write_text("load_rows")
    with renamed_repo(tmp_path, "load_rows", "x_y") as n:
        assert n == 1 and "def x_y" in f.read_text()
    assert f.read_text() == "def load_rows():\n    return 1\n"


def test_build_cli(tmp_path):
    (tmp_path / "src" / "o__r" / "pkg").mkdir(parents=True)
    (tmp_path / "src" / "o__r" / "pkg" / "store.py").write_text(CONTEXT)
    targets = tmp_path / "targets.jsonl"
    targets.write_text(json.dumps(TARGET) + "\n")
    out = tmp_path / "pairs.jsonl"
    main(["build", "--targets", str(targets), "--src", str(tmp_path / "src"), "--out", str(out)])
    rows = [json.loads(ln) for ln in out.open()]
    assert {r["edit"] for r in rows} == {"remove", "rename", "distractor"}
    assert len({r["target_id"] for r in rows}) == 3
