import json
import textwrap
from pathlib import Path

from rg5.data.targets import extract_repo
from rg5.evaluate import base_continuation, candidate_code, exception_of, splice

SRC = textwrap.dedent('''
    from pkg.util import helper

    LIMIT = 3


    def top(x):
        """Clamp then help."""
        y = min(x, LIMIT)
        return helper(y)


    class Box:
        def __init__(self, v):
            self.v = v
            self.n = 0

        def bump(self, k):
            self.n += k
            return self.v + self.n
''').lstrip()


def make_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    (repo / "pkg").mkdir(parents=True)
    (repo / "pkg" / "__init__.py").write_text("")
    (repo / "pkg" / "mod.py").write_text(SRC)
    lines = {str(i): ["tests/test_m.py::test_a|run"] for i in range(1, 25)}
    cov = {"files": {"pkg/mod.py": {"contexts": lines}}}
    (tmp_path / "coverage.json").write_text(json.dumps(cov))
    return repo


def test_extracts_covered_functions_methods_classes(tmp_path):
    repo = make_repo(tmp_path)
    ts = {t.qualname: t for t in extract_repo(repo, "o/r", 1, "sha", tmp_path / "coverage.json")}
    assert set(ts) == {"top", "Box.__init__", "Box.bump", "Box"}
    top = ts["top"]
    assert top.has_docstring and top.deps == ["LIMIT", "helper"]
    assert top.skeleton == 'def top(x):\n    """Clamp then help."""\n'
    assert "# <<< function `top` goes here >>>" in top.context and "min(x" not in top.context
    assert ts["Box.bump"].deps == ["self.n", "self.v"]
    assert ts["Box"].covering_tests == ["tests/test_m.py::test_a"]


def test_uncovered_targets_are_dropped(tmp_path):
    repo = make_repo(tmp_path)
    (tmp_path / "coverage.json").write_text(json.dumps({"files": {}}))
    assert extract_repo(repo, "o/r", 1, "sha", tmp_path / "coverage.json") == []


def test_instruct_output_is_spliced_back_with_indent(tmp_path):
    repo = make_repo(tmp_path)
    t = next(
        vars(t)
        for t in extract_repo(repo, "o/r", 1, "s", tmp_path / "coverage.json")
        if t.qualname == "Box.bump"
    )
    out = "Sure:\n```python\ndef bump(self, k):\n    return 42\n```\nDone."
    code, why = candidate_code(t, {"completion": out}, instruct=True)
    assert why == "ok"
    new = splice(SRC, t, code)
    assert "        return 42" in new and "self.n += k" not in new
    assert new.count("def __init__") == 1


def test_no_target_and_syntax_error():
    t = {"qualname": "f", "kind": "function", "skeleton": "def f(x):\n"}
    assert candidate_code(t, {"completion": "```python\ndef g():\n    pass\n```"}, True) == (
        None,
        "no_target",
    )
    assert candidate_code(t, {"completion": "```python\ndef f(:\n```"}, True) == (
        None,
        "syntax_error",
    )


def test_base_continuation_stops_at_dedent():
    full = base_continuation("def f(x):\n", "    return x\n\ndef g():\n    pass\n", "")
    assert full == "def f(x):\n    return x\n"


def test_exception_of_reads_last_E_line():
    tb = "x\nE   KeyError: 'a'\nmore\nE   AttributeError: 'Box' object has no attribute 'w'\n"
    assert exception_of(tb, "") == ("AttributeError", "'Box' object has no attribute 'w'")


def test_body_only_answer_is_put_under_the_skeleton():
    t = {
        "qualname": "C.m",
        "kind": "method",
        "skeleton": '    def m(self, x):\n        """Doc."""\n',
    }
    code, why = candidate_code(
        t, {"completion": "```python\n    y = x + 1\n    return y\n```"}, True
    )
    assert why == "ok_body_only"
    assert code == 'def m(self, x):\n    """Doc."""\n    y = x + 1\n    return y\n'


def test_splice_keeps_crlf():
    t = {"start_line": 2, "end_line": 2, "indent": ""}
    assert splice("a = 1\r\nb = 2\r\n", t, "b = 3\n") == "a = 1\r\nb = 3\r\n"


def test_exception_names():
    assert (
        exception_of("", "AttributeError: 'X' object has no attribute 'y'")[0] == "AttributeError"
    )
    assert exception_of("E   assert 1 == 2", "assert 1 == 2")[0] == "AssertionError"
    assert exception_of("E   sqlite3.OperationalError: no such table", "")[0] == "OperationalError"
    assert exception_of("", "FAILURE")[0] == "Other"
