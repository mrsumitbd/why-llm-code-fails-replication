from pathlib import Path

from rg5.data.envs import install_script, pytest_in_container


def _script(method):
    return install_script(method, Path("/r/src/a"), Path("/r/envs/a/venv"),
                          "2026-01-01T00:00:00Z", "/bin/uv", Path("/r/uv-cache"))  # fmt: skip


def test_uv_sync_uses_project_env_and_pin():
    s = _script("uv-sync")
    assert (
        "UV_PROJECT_ENVIRONMENT=/r/envs/a/venv /bin/uv sync --exclude-newer 2026-01-01T00:00:00Z"
        in s
    )
    assert "uv venv" not in s
    assert s.strip().endswith("pytest-timeout || exit 1")


def test_fallback_uses_part_after_arrow():
    s = _script("uv-sync-failed>editable[test,dev]+requirements-dev.txt")
    assert " sync " not in s
    assert "/bin/uv venv /r/envs/a/venv" in s
    assert '-e ".[test,dev]"' in s and "-r requirements-dev.txt" in s


def test_pytest_only_installs_tools_only():
    s = _script("pytest-only")
    assert "-e " not in s and " -r " not in s
    assert "pytest-cov" in s


def test_pytest_command_mounts_sqfs():
    cmd = pytest_in_container(Path("/r"), "o__n", "3.12", ["-x"])
    assert "/r/envs/o__n/venv.sqfs:/opt/venv:image-src=/" in cmd
    assert cmd[cmd.index("--home") + 1] == "/r/envs/o__n/home:/home/rg5"
    assert cmd[cmd.index("--pwd") + 1] == "/r/src/o__n"
    assert "/r/base/py3.12-bookworm.sif" in cmd and cmd[-1] == "-x"


def test_python_310_read_as_string(tmp_path):
    from rg5.data.envs import recipes

    f = tmp_path / "r.csv"
    f.write_text("full_name,split,rank,python\na/b,test,1,3.10\n")
    assert recipes(["test"], f)["python"].tolist() == ["3.10"]


def test_fetch_keeps_workspace_members_drops_root(tmp_path):
    import subprocess

    from rg5.data.envs import fetch_script

    s = fetch_script("uv-sync", Path("/r/src/a"), tmp_path, Path("/wh"), "2026-01-01", "uv",
                     Path("/c"))  # fmt: skip
    grep = next(ln for ln in s.splitlines() if "reqs.compiled.txt >" in ln)
    (tmp_path / "reqs.compiled.txt").write_text(
        "-e .\n-e file:///r/src/a\n-e ./packages/core\nrequests==2.32.0\n-e .[test]\n"
    )
    subprocess.run(grep, shell=True, check=True)
    assert (tmp_path / "reqs.txt").read_text().split() == [
        "-e",
        "./packages/core",
        "requests==2.32.0",
    ]


def test_build_requires_defaults_and_parse():
    from rg5.data.envs import DEFAULT_BUILD_REQUIRES, build_requires

    assert build_requires(None) == DEFAULT_BUILD_REQUIRES
    assert build_requires('[build-system]\nrequires = ["hatchling", "hatch-vcs"]\n') == [
        "hatchling",
        "hatch-vcs",
    ]
    assert build_requires("[project]\nname='x'\n") == DEFAULT_BUILD_REQUIRES


def test_offline_script_has_no_network_path():
    from rg5.data.envs import offline_script

    s = offline_script("editable[test,dev]", Path("/s"), Path("/e"), Path("/v"), Path("/wh"),
                       "uv", Path("/c"))  # fmt: skip
    installs = [ln for ln in s.splitlines() if " pip install " in ln]
    assert installs and all("--offline --no-index --find-links /wh" in ln for ln in installs)
    assert "UV_OFFLINE=1" in s and "SETUPTOOLS_SCM_PRETEND_VERSION" in s


def test_run_tests_through_container(tmp_path):
    import sys

    from rg5.evaluate import run_tests

    src = tmp_path / "src"
    src.mkdir()
    (src / "test_a.py").write_text(
        "def test_ok():\n    assert 1\n\ndef test_bad():\n    assert 0\n"
    )

    class Fake:
        inner_src = src  # in-container path of the tree (here: the same)
        seen: list = []  # noqa: RUF012

        def tmp_dir(self):
            return tmp_path

        def pytest(self, args):
            self.seen.append(args)
            args = [a for a in args if a != "--no-cov"]  # pytest-cov may be absent here
            return [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", *args]

    rc, fails, _ = run_tests(src, None, ["test_a.py::test_ok"], 60, Fake())
    assert rc == 0 and fails == []
    assert f"--rootdir={src}" in Fake.seen[0] and Fake.seen[0][0] == "--no-cov"
    rc, fails, _ = run_tests(src, None, ["test_a.py"], 60, Fake())
    assert rc == 1 and len(fails) == 1


def test_container_command_uses_build_python(tmp_path):
    import json

    from rg5.data.envs import Container

    env = tmp_path / "envs" / "o__n"
    env.mkdir(parents=True)
    (env / "build.json").write_text(json.dumps({"python": "3.11"}))
    cmd = Container.for_repo(tmp_path, "o/n").pytest(["-x"])
    assert str(tmp_path / "base" / "py3.11-bookworm.sif") in cmd and cmd[-1] == "-x"
    assert Container.for_repo(tmp_path, "o/n").inner_src == tmp_path / "src" / "o__n"
    assert (env / "home").is_dir()


def test_pack_and_materialize_src(tmp_path):
    from rg5.data.envs import materialize, pack_src, src_tar, unpack_in_place

    tree = tmp_path / "src" / "o__n"
    (tree / "pkg").mkdir(parents=True)
    (tree / "pkg" / "m.py").write_text("x = 1\n")
    (tree / ".rg5-checkout").write_text("sha")
    assert pack_src(tmp_path, "o__n")
    assert src_tar(tmp_path, "o__n").exists() and list(tree.iterdir()) == []  # mount point
    real, binds = materialize(tmp_path, "o__n", tmp_path / "work")
    assert (real / "pkg" / "m.py").read_text() == "x = 1\n"
    assert binds == [f"{real}:{tree}"]
    unpack_in_place(tmp_path, "o__n")
    assert (tree / "pkg" / "m.py").exists()


def test_loose_checkout_is_used_directly(tmp_path):
    from rg5.data.envs import materialize

    tree = tmp_path / "src" / "o__n"
    tree.mkdir(parents=True)
    assert materialize(tmp_path, "o__n", tmp_path / "w") == (tree, [])


def test_failing_tests_match_node_ids():
    from rg5.data.envs import is_failing

    failing = {"tests.test_x.TestC.test_a", "test_y.test_b[1]"}
    assert is_failing("tests/test_x.py::TestC::test_a", failing)
    assert is_failing("pkg/tests/test_y.py::test_b[1]", failing)
    assert not is_failing("tests/test_x.py::TestC::test_ok", failing)
    assert not is_failing("tests/test_x.py::test_a", failing)


def test_coverage_db_reads_per_file_contexts(tmp_path):
    import sqlite3

    from rg5.data.targets import CoverageDB, _numbits_to_nums

    assert _numbits_to_nums(bytes([0b00000110, 0b1])) == [1, 2, 8]
    repo = tmp_path / "repo"
    (repo / "pkg").mkdir(parents=True)
    (repo / "pkg" / "m.py").write_text("x = 1\n")
    db = sqlite3.connect(tmp_path / ".coverage")
    db.executescript(
        "create table file (id integer primary key, path text);"
        "create table context (id integer primary key, context text);"
        "create table line_bits (file_id integer, context_id integer, numbits blob);"
    )
    db.execute("insert into file values (1, '/elsewhere/src/o__n/pkg/m.py')")
    db.execute("insert into context values (1, 'tests/t.py::test_a|run')")
    db.execute("insert into line_bits values (1, 1, ?)", (bytes([0b00000100]),))
    db.commit()
    cov = CoverageDB(tmp_path / ".coverage", repo)
    assert cov.get("pkg/m.py") == {"contexts": {"2": ["tests/t.py::test_a|run"]}}
    assert cov.get("pkg/other.py") is None


def test_list_freezes_index_space(tmp_path):
    from argparse import Namespace

    from rg5.data.envs import _fetched, recipes

    names = list(recipes(["train"]).full_name[:3])[::-1]
    lst = tmp_path / "l.txt"
    lst.write_text("\n".join(names) + "\n")
    got = _fetched(Namespace(list=lst, root=tmp_path, splits="test,dev"))
    assert [r.full_name for r in got] == names


def test_git_url_deps_become_wheel_files(tmp_path):
    import subprocess
    import sys

    import pytest

    from rg5.data.envs import GIT_WHEELS_PY

    repo = tmp_path / "tiny"
    (repo / "tiny").mkdir(parents=True)
    (repo / "tiny" / "__init__.py").write_text("")
    (repo / "pyproject.toml").write_text(
        '[build-system]\nrequires = ["setuptools"]\nbuild-backend = "setuptools.build_meta"\n'
        '[project]\nname = "tiny"\nversion = "0.1"\n'
    )
    g = ["git", "-C", str(repo), "-c", "user.email=a@b", "-c", "user.name=a"]
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    subprocess.run([*g, "add", "."], check=True)
    subprocess.run([*g, "commit", "-qm", "x"], check=True)
    env = tmp_path / "env"
    env.mkdir()
    line = f"tiny @ git+file://localhost{repo}"
    (env / "reqs.txt").write_text(f"numpy==2.0.0\n{line}\n")
    (env / "reqs.download.txt").write_text(f"numpy==2.0.0\n{line}\n")
    script = tmp_path / "g.py"
    script.write_text(GIT_WHEELS_PY)
    p = subprocess.run(
        [sys.executable, str(script), str(env)], capture_output=True, text=True, check=False
    )
    if p.returncode and "setuptools" in p.stderr:
        pytest.skip("no index for build isolation")
    assert p.returncode == 0, p.stderr
    reqs = (env / "reqs.txt").read_text().splitlines()
    assert reqs[0] == "numpy==2.0.0" and reqs[1].endswith(".whl") and "gitwheels" in reqs[1]
    assert (env / "reqs.download.txt").read_text() == "numpy==2.0.0\n"
