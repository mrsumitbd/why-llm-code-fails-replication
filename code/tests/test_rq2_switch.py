from rg5.rq1.attrprobe import RepoIndex
from rg5.rq2 import switch


def test_token_prefix():
    assert switch.token_prefix(".fetch") == "fetch"
    assert switch.token_prefix(" get") == "get"
    assert switch.token_prefix("._") == "_"
    assert switch.token_prefix("(") is None and switch.token_prefix("\n") is None
    assert switch.starts_member("fe", {"fetch"}) and not switch.starts_member(None, {"x"})


def test_object_members_self_with_base(tmp_path):
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "a.py").write_text(
        "class Base:\n    def fetch(self):\n        pass\n\n"
        "class Client(Base):\n    def __init__(self):\n        self.timeout = 1\n\n"
        "    def run(self):\n        pass\n"
    )
    idx = RepoIndex(tmp_path)
    target = {"file": "pkg/a.py", "qualname": "Client.run"}
    code = "def run(self):\n    return self.request()\n"
    mem = switch.object_members(idx, target, code, 1, len("    return self."))
    assert {"fetch", "timeout", "run"} <= mem and "request" not in mem


def test_summarise():
    items = [
        {"base_top5": [[".request", -0.1], [".fetch", -3.0], ["(", -4.0], [".zzz", -5.0]],
         "members": {"fetch", "timeout"},
         "edits": {"to_existing@4": [[".fetch", -0.2]], "to_missing@4": [[".request", -0.3]]}},
        {"base_top5": [[".error", -0.1], [".err", -2.0]], "members": {"timeout"},
         "edits": {"to_existing@4": [[".timeout", -0.1]], "to_missing@4": [["(", -0.5]]}},
    ]  # fmt: skip
    s = switch.summarise(items)
    assert s["base_top1_is_member_prefix"] == 0.0
    assert s["base_alternatives_member_rate"] == round(1 / 3, 4)  # fetch yes, zzz no, err no
    assert s["edits"]["to_existing@4"] == {
        "switched": 2,
        "switched_to_identifier": 2,
        "member_rate": 1.0,
    }
    assert s["edits"]["to_missing@4"]["switched"] == 1
    assert s["edits"]["to_missing@4"]["member_rate"] is None


def test_paired_ci():
    mk = lambda repo, ex, mi: {"repo": repo, "members": {"fetch"},
                               "base_top5": [[".request", -0.1], [".fetch", -2.0]],
                               "edits": {"to_existing@2": [[ex, -0.1]], "to_missing@2": [[mi, -0.1]]}}  # fmt: skip
    items = [mk("r1", ".fetch", ".zzz"), mk("r2", ".fetch", ".request"), mk("r3", ".zzz", ".fetch")]
    p = switch.paired_ci(items)
    b = p["2"]
    assert abs(b["existing_switch_to_member"]["mean"] - 2 / 3) < 1e-3
    assert abs(b["missing_switch_to_member"]["mean"] - 1 / 3) < 1e-3
    assert abs(b["existing_minus_missing"]["mean"] - 1 / 3) < 1e-3
    assert b["missing_member_given_switch"]["n"] == 2  # r2 did not switch under to_missing
    assert p["base_alternatives_member_rate"]["mean"] == 1.0
