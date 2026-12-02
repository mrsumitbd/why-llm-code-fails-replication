"""Run a repo's pytest suite offline inside Apptainer, as validated by the Narval smoke test.

Layout per repo (built on the login node, which has internet):

    <work>/base-py3.XX.sif         shared image, e.g. from docker://python:3.13-slim
    <work>/repos/<owner__name>/src         checkout at snapshot_sha
    <work>/repos/<owner__name>/venv.sqfs   uv-built venv packed with mksquashfs

The venv is packed into one squashfs file because Narval's /scratch caps at 1M files and
one loose venv holds 600–2,600. Lessons from the smoke test that this module encodes:

* mount the squashfs with `-B venv.sqfs:/opt/venv:image-src=/` (not `--overlay` on a /scratch path);
* call `python -m pytest`, because console-script shebangs hold the build-time absolute path;
* `--cleanenv --containall` and no proxy variables, so a run cannot reach the network.
"""

from __future__ import annotations

import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

# Same outcome labels as the PyRepo Snapshots `builds.outcome` column.
PYTEST_OUTCOMES = {
    0: "passed",
    1: "tests_failed",
    2: "interrupted",
    3: "internal_error",
    4: "usage_error",
    5: "no_tests",
    -9: "oom",
    137: "oom",
}


def outcome(exit_code: int | None, timed_out: bool = False) -> str:
    if timed_out:
        return "timeout"
    if exit_code is None:
        return "internal_error"
    return PYTEST_OUTCOMES.get(exit_code, f"exit_{exit_code}")


def repo_dirname(full_name: str) -> str:
    return full_name.replace("/", "__")


@dataclass(frozen=True)
class RepoEnv:
    base_sif: Path
    venv_sqfs: Path
    src: Path  # repo checkout (pristine, or a copy with a generated body spliced in)

    def pytest_cmd(
        self,
        pytest_args: list[str] | None = None,
        junit_xml: str | None = None,
        apptainer: str = "apptainer",
    ) -> list[str]:
        cmd = [
            apptainer, "exec",
            "--cleanenv", "--containall", "--no-home",
            "-B", f"{self.venv_sqfs}:/opt/venv:image-src=/",
            "-B", f"{self.src}:/work/repo",
            "--pwd", "/work/repo",
            "--env", "PYTHONDONTWRITEBYTECODE=1",
            str(self.base_sif),
            "/opt/venv/bin/python", "-m", "pytest",
            "-p", "no:cacheprovider", "-q", "--tb=long",
        ]  # fmt: skip
        if junit_xml:
            cmd += [f"--junitxml={junit_xml}"]
        return cmd + list(pytest_args or [])


@dataclass
class TestRun:
    exit_code: int | None
    outcome: str
    seconds: float
    stdout: str
    stderr: str


def run_pytest(
    env: RepoEnv,
    pytest_args: list[str] | None = None,
    timeout_s: int = 1800,
    junit_xml: str | None = None,
) -> TestRun:
    """Run the suite (or selected tests). `junit_xml` is a path *inside* the container,
    e.g. /work/repo/.rg5-junit.xml, so it lands in the bound checkout."""
    cmd = env.pytest_cmd(pytest_args, junit_xml)
    t0 = time.monotonic()
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s, check=False)
        return TestRun(
            p.returncode, outcome(p.returncode), time.monotonic() - t0, p.stdout, p.stderr
        )
    except subprocess.TimeoutExpired as e:
        out = e.stdout.decode(errors="replace") if isinstance(e.stdout, bytes) else (e.stdout or "")
        err = e.stderr.decode(errors="replace") if isinstance(e.stderr, bytes) else (e.stderr or "")
        return TestRun(None, outcome(None, timed_out=True), time.monotonic() - t0, out, err)
