from pathlib import Path

from rg5.exec.apptainer import RepoEnv, outcome, repo_dirname


def test_outcome_labels_match_builds_table():
    assert outcome(0) == "passed"
    assert outcome(1) == "tests_failed"
    assert outcome(5) == "no_tests"
    assert outcome(None, timed_out=True) == "timeout"
    assert outcome(42) == "exit_42"


def test_pytest_cmd_is_offline_and_uses_packed_venv():
    env = RepoEnv(Path("/s/base.sif"), Path("/s/r/venv.sqfs"), Path("/s/r/src"))
    cmd = env.pytest_cmd(["tests/test_a.py::test_x"], junit_xml="/work/repo/.rg5.xml")
    assert cmd[:2] == ["apptainer", "exec"]
    assert "--cleanenv" in cmd and "--containall" in cmd
    assert "/s/r/venv.sqfs:/opt/venv:image-src=/" in cmd
    i = cmd.index("/s/base.sif")
    assert cmd[i + 1 : i + 4] == ["/opt/venv/bin/python", "-m", "pytest"]
    assert cmd[-2:] == ["--junitxml=/work/repo/.rg5.xml", "tests/test_a.py::test_x"]


def test_repo_dirname():
    assert repo_dirname("owner/name") == "owner__name"
