"""Rebuild each pilot repo's environment and record which tests cover which lines.

Replicates the PyRepo Snapshots build recipe (uv, dependencies pinned with --exclude-newer at
the snapshot date, install method taken from the canonical build) and then runs the whole
suite once under coverage with per-test contexts. The coverage map tells us which tests
exercise a target, so a generated target is checked by running only those tests.

    python -m rg5.pilot.build_env --pilot data/pilot --jobs 3

Per repo it writes <pilot>/envs/<owner__name>/{venv/, build.json, coverage.json}.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from rg5.exec.apptainer import outcome, repo_dirname

EXTRA_PLUGINS = ["pytest-asyncio", "pytest-mock", "anyio", "pytest-timeout"]

COVERAGERC = """[run]
data_file = {data_file}
source = {src}
omit =
    {venv}/*
    */site-packages/*

[json]
show_contexts = True
"""


def _run(cmd, cwd, env, timeout, log):
    log.append("$ " + " ".join(map(str, cmd)))
    p = subprocess.run(
        cmd, cwd=cwd, env=env, capture_output=True, text=True, timeout=timeout, check=False
    )
    log.append((p.stdout + p.stderr)[-4000:])
    return p.returncode


def install(src: Path, venv: Path, method: str, exclude_newer: str, log: list[str]) -> bool:
    env = {
        **os.environ,
        "UV_EXCLUDE_NEWER": exclude_newer,
        "VIRTUAL_ENV": str(venv),
        "UV_PROJECT_ENVIRONMENT": str(venv),
    }
    py = "3.13"
    if _run(["uv", "venv", "-q", "--python", py, str(venv)], src, env, 300, log):
        return False
    pip = ["uv", "pip", "install", "-q", "--python", str(venv / "bin/python")]
    ok = True
    steps = method.split(">")[-1]  # "uv-sync-failed>editable[...]" -> use the fallback
    for part in steps.split("+"):
        if part == "uv-sync":
            ok &= (
                _run(["uv", "sync", "-q", "--all-extras", "--dev", "--frozen"], src, env, 900, log)
                == 0
                or _run(["uv", "sync", "-q", "--all-extras", "--dev"], src, env, 900, log) == 0
            )
        elif part.endswith("editable[test,dev]"):
            if _run(pip + ["-e", ".[test,dev]"], src, env, 900, log):
                ok &= _run(pip + ["-e", "."], src, env, 900, log) == 0
        elif part.startswith("requirements") and part != "requirements" or part.endswith(".txt"):
            ok &= _run(pip + ["-r", part], src, env, 900, log) == 0
    # pytest + coverage are tooling, not repo deps: allow current releases
    tool_env = {**env}
    tool_env.pop("UV_EXCLUDE_NEWER")
    ok &= _run(pip + ["pytest", "coverage", "pytest-cov"], src, tool_env, 300, log) == 0
    return ok


def run_suite(src: Path, venv: Path, out: Path, log: list[str], timeout: int = 900) -> int | None:
    rc = out / ".coveragerc"
    rc.write_text(COVERAGERC.format(data_file=out / ".coverage", src=src, venv=venv))
    py = str(venv / "bin/python")
    env = {k: v for k, v in os.environ.items() if not k.lower().endswith("_proxy")}
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    # pytest-cov's per-test contexts are pytest node ids ("tests/t.py::test_a|run"),
    # which can be passed straight back to pytest to rerun only the covering tests.
    cmd = [py, "-m", "pytest", "-q", "-p", "no:cacheprovider", f"--cov={src}",
           f"--cov-config={rc}", "--cov-context=test", f"--cov-report=json:{out / 'coverage.json'}"]  # fmt: skip
    try:
        code = _run(cmd, src, env, timeout, log)
    except subprocess.TimeoutExpired:
        log.append("TIMEOUT")
        return None
    return code


def build_one(row, pilot: Path) -> dict:
    name = repo_dirname(row.full_name)
    src = (pilot / "src" / name).resolve()
    out = (pilot / "envs" / name).resolve()
    venv = out / "venv"
    if (out / "build.json").exists():
        rec = json.loads((out / "build.json").read_text())
        if rec.get("outcome") == "passed":
            return rec
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    log: list[str] = []
    t0 = time.monotonic()
    installed = install(src, venv, row.install_method, row.exclude_newer, log)
    code = run_suite(src, venv, out, log)
    if code not in (0, None):
        # same fallback RealEval's harness applies: common pytest plugins
        _run(["uv", "pip", "install", "-q", "--python", str(venv / "bin/python"), *EXTRA_PLUGINS],
             src, dict(os.environ), 300, log)  # fmt: skip
        code = run_suite(src, venv, out, log)
    rec = {
        "full_name": row.full_name,
        "install_method": row.install_method,
        "installed": installed,
        "pytest_exit": code,
        "outcome": outcome(code, timed_out=code is None),
        "seconds": round(time.monotonic() - t0),
    }
    (out / "build.json").write_text(json.dumps(rec, indent=2))
    (out / "build.log").write_text("\n".join(log))
    return rec


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m rg5.pilot.build_env")
    p.add_argument("--pilot", type=Path, default=Path("data/pilot"))
    p.add_argument("--builds", type=Path, required=True, help="builds.parquet from the dataset")
    p.add_argument("--jobs", type=int, default=3)
    p.add_argument("--only", nargs="*")
    args = p.parse_args(argv)
    repos = pd.read_csv(args.pilot / "repos.csv")
    b = pd.read_parquet(args.builds)
    b = b[b["is_canonical"].astype(bool)][["full_name", "install_method", "exclude_newer"]]
    b["exclude_newer"] = pd.to_datetime(b["exclude_newer"], utc=True).dt.strftime(
        "%Y-%m-%dT%H:%M:%SZ"
    )
    repos = repos.merge(b, on="full_name", how="left")
    if args.only:
        repos = repos[repos["full_name"].isin(args.only)]
    with ThreadPoolExecutor(args.jobs) as ex:
        for rec in ex.map(lambda r: build_one(r, args.pilot), repos.itertuples()):
            print(json.dumps(rec), flush=True)


if __name__ == "__main__":
    main()
