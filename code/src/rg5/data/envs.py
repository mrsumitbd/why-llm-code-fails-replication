"""Build the main-study repository environments on Narval, record test coverage, extract
candidate targets.

Follows the recipe validated by the Nov 10 smoke test (scripts/narval/smoke/): each venv is
built with uv *inside* a python:3.X-bookworm Apptainer image (full image: compilers for
sdists) so interpreter paths match at run time, and packed into one squashfs file because
/scratch allows 1M files. Tests run offline with the venv mounted at /opt/venv.

The login node (internet, but 6 cores per user and no heavy work by Alliance policy) only
*fetches*: clone at snapshot_sha, resolve the pinned dependency set (uv, --exclude-newer the
snapshot date) and download every wheel/sdist plus the build backends into a shared
wheelhouse. Compute nodes (no internet) then install offline from the wheelhouse, compile
what needs compiling, pack, and run the suite with coverage, one array task per repo.
Repos whose offline install fails can be rebuilt the old way on the login node
(`build-login --only-failed`).

Layout under ROOT (default $SCRATCH/rg5/study):

    base/py3.X-bookworm.sif         one image per Python version
    wheelhouse/                     shared downloads (one file per distribution)
    src/<owner__name>.tar           checkout at snapshot_sha (.git removed), one file per
                                    repo (/scratch allows 1M files); jobs extract it to
                                    node-local disk and bind it at src/<owner__name>/
    envs/<owner__name>/reqs.txt     pinned dependency set (fetch)
    envs/<owner__name>/fetch.json, build.json, coverage_run.json (+ .log files)
    envs/<owner__name>/venv.sqfs    packed venv
    envs/<owner__name>/.coverage      coverage.py SQLite data with per-test contexts
    candidates/<owner__name>.jsonl  targets extracted from the coverage map

Steps:

    # login node
    python -m rg5.data.envs bases
    python -m rg5.data.envs fetch --jobs 4
    # compute nodes: build + coverage per repo (scripts/narval/study_envs.sbatch,
    # array size from `python -m rg5.data.envs count`)
    python -m rg5.data.envs build --index $SLURM_ARRAY_TASK_ID
    python -m rg5.data.envs coverage --index $SLURM_ARRAY_TASK_ID
    # optional fallback on the login node, then coverage for those
    python -m rg5.data.envs build-login --only-failed --jobs 2
    # then: python -m rg5.data.sample --candidates $ROOT/candidates ...
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import tarfile
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

from rg5.exec.apptainer import outcome, repo_dirname

RECIPES = Path("study/build_recipes.csv")
BASE_TAG = "bookworm"  # full Debian image: slim lacks the compilers some sdists need
TOOLS = ["pytest", "coverage", "pytest-cov", "pytest-asyncio", "pytest-mock", "anyio",
         "pytest-timeout"]  # fmt: skip
# .git is removed after checkout, so setuptools-scm / hatch-vcs need a version handed in.
SCM_ENV = "export SETUPTOOLS_SCM_PRETEND_VERSION=0.0.0"
DEFAULT_BUILD_REQUIRES = ["setuptools>=40.8.0", "wheel"]
# get_requires_for_build_editable extras that build-system.requires does not list
# (hatchling needs `editables`; setuptools PEP 660 editables need >=64). Always fetched.
EDITABLE_BUILD_EXTRAS = ["editables", "setuptools>=64", "wheel"]
COVERAGERC = """[run]
data_file = {data_file}
source = {src}
omit =
    */site-packages/*

[json]
show_contexts = True
"""


def default_root() -> Path:
    return Path(os.environ.get("RG5_STUDY", Path(os.environ.get("SCRATCH", ".")) / "rg5/study"))


def recipes(splits: list[str], path: Path = RECIPES) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"python": str})  # 3.10 must not become 3.1
    return df[df["split"].isin(splits)].sort_values("rank").reset_index(drop=True)


def install_script(method: str, src: Path, venv: Path, exclude_newer: str, uv: str,
                   cache: Path) -> str:  # fmt: skip
    """Shell script run inside the base image (same steps as the smoke test and the
    PyRepo Snapshots harness). Repo dependencies are pinned to the snapshot date; the test
    tooling (pytest, coverage, common plugins) is not, as in the pilot."""
    py = f"{venv}/bin/python"
    pin = f"--exclude-newer {exclude_newer}"
    lines = [
        "set -x",
        f"export UV_CACHE_DIR={cache} UV_LINK_MODE=copy UV_PYTHON=/usr/local/bin/python3"
        + " UV_PYTHON_DOWNLOADS=never",
        SCM_ENV,
        f"cd {src}",
    ]
    steps = method.split(">")[-1]  # "uv-sync-failed>editable[...]" -> use the fallback
    parts = steps.split("+")
    if "uv-sync" in parts:
        lines.append(f"UV_PROJECT_ENVIRONMENT={venv} {uv} sync {pin} --all-extras --dev || exit 1")
    else:
        lines.append(f"{uv} venv {venv} || exit 1")
    for part in parts:
        if part.endswith("editable[test,dev]"):
            lines.append(f'{uv} pip install --python {py} {pin} -e ".[test,dev]" || '
                         f"{uv} pip install --python {py} {pin} -e . || exit 1")  # fmt: skip
        elif part.endswith(".txt"):
            lines.append(f"{uv} pip install --python {py} {pin} -r {part} || exit 1")
    lines.append(f"{uv} pip install --python {py} {' '.join(TOOLS)} || exit 1")
    return "\n".join(lines) + "\n"


def _parts(method: str) -> list[str]:
    return method.split(">")[-1].split("+")  # "uv-sync-failed>editable[...]" -> fallback


def editable_extras(method: str) -> bool:
    return any(p.endswith("editable[test,dev]") for p in _parts(method))


def installs_project(method: str) -> bool:
    parts = _parts(method)
    return "uv-sync" in parts or editable_extras(method)


GIT_WHEELS_PY = """\
import pathlib, shutil, subprocess, sys, tempfile
env = pathlib.Path(sys.argv[1])
dl, rq = env / "reqs.download.txt", env / "reqs.txt"
git = [ln for ln in dl.read_text().splitlines() if " @ git+" in ln]
if git:
    out = env / "gitwheels"
    out.mkdir(exist_ok=True)
    rq_text = rq.read_text()
    for ln in git:
        d = tempfile.mkdtemp()
        subprocess.run([sys.executable, "-m", "pip", "wheel", "--no-deps", "-q",
                        "--disable-pip-version-check", "-w", d, ln.strip()], check=True)
        (w,) = pathlib.Path(d).glob("*.whl")
        w = pathlib.Path(shutil.move(str(w), out / w.name))
        rq_text = rq_text.replace(ln, str(w))
    rq.write_text(rq_text)
    dl.write_text("".join(x + "\\n" for x in dl.read_text().splitlines() if " @ git+" not in x))
"""


def fetch_script(method: str, src: Path, env: Path, wheelhouse: Path, exclude_newer: str,
                 uv: str, cache: Path) -> str:  # fmt: skip
    """Login-node script (inside the base image): resolve the repo's pinned dependency set
    into envs/<name>/reqs.txt and download it into the wheelhouse. No compiling: pip only
    prepares sdist metadata."""
    pin = f"--exclude-newer {exclude_newer}"
    parts = _parts(method)
    lines = [
        "set -x",
        f"export UV_CACHE_DIR={cache} PIP_CACHE_DIR={cache}/pip UV_PYTHON=/usr/local/bin/python3"
        + " UV_PYTHON_DOWNLOADS=never",  # caches in the temp dir, never in $HOME
        SCM_ENV,
        f"cd {src}",
        f"printf '%s\\n' {' '.join(TOOLS)} > {env}/reqs.in",
    ]
    if "uv-sync" in parts:
        lines.append(f"{uv} export {pin} --all-extras --dev --no-hashes --no-emit-project "
                     f"--no-header -o {env}/reqs.export.txt || exit 1")  # fmt: skip
        lines.append(f"echo '-r {env}/reqs.export.txt' >> {env}/reqs.in")
    for part in parts:
        if part.endswith("editable[test,dev]"):
            lines.append(f"echo '-e .[test,dev]' >> {env}/reqs.in")
        elif part.endswith(".txt"):
            lines.append(f"echo '-r {src}/{part}' >> {env}/reqs.in")
    # PyTorch local-version pins (torch==2.7.1+cu128, +cpu) live on PyTorch's own index,
    # which uv export / requirement files do not carry over: add it as an extra index.
    lines.append(
        f"IDX=$(cat {env}/reqs.in {env}/reqs.export.txt pyproject.toml "
        + " ".join(f"{src}/{q}" for q in parts if q.endswith(".txt"))
        + " 2>/dev/null | grep -oE '[+](cu[0-9]+|cpu|rocm[0-9.]+)\\b' | sort -u"
        + " | sed 's#^+#--extra-index-url https://download.pytorch.org/whl/#'"
        + " | tr '\\n' ' ')"
    )
    lines.append(f"{uv} pip compile {pin} $IDX --index-strategy unsafe-best-match --no-header "
                 f"--no-annotate {env}/reqs.in -o {env}/reqs.compiled.txt || exit 1")  # fmt: skip
    # the project itself is installed from src at build time, not from the wheelhouse
    # (workspace members, "-e ./pkg", stay: they install from src offline)
    lines.append(f"grep -v -E '^-e (\\.|file://{src})(\\[[^]]*\\])? *$' "
                 f"{env}/reqs.compiled.txt > {env}/reqs.txt")  # fmt: skip
    lines.append(f"grep -v -E '^(-e |\\.|/|file:)' {env}/reqs.txt > {env}/reqs.download.txt")
    # pins resolved through a [tool.uv.index] (no "+cuXXX" text before compiling): take the
    # local versions of the compiled set and any PyTorch index URL the project names
    lines.append(
        f"IDX=\"$IDX $( (grep -oE '[+](cu[0-9]+|cpu|rocm[0-9.]+)\\b' {env}/reqs.txt"
        + " | sed 's#^+#https://download.pytorch.org/whl/#';"
        + " grep -ohE 'https://download.pytorch.org/whl/[a-z0-9.]+' pyproject.toml 2>/dev/null)"
        + " | sort -u | sed 's#^#--extra-index-url #' | tr '\\n' ' ')\""
    )
    # git-URL pins ("pkg @ git+https://...@sha") can't be fetched offline: build each into a
    # per-repo wheel dir (names may clash across repos) and point reqs.txt at the wheel file
    lines.append(f"python3 - {env} <<'PYEOF' || exit 1\n{GIT_WHEELS_PY}PYEOF")
    lines.append(f"python3 -m pip download --disable-pip-version-check --no-deps -q $IDX "
                 f"-d {wheelhouse} -r {env}/reqs.download.txt || exit 1")  # fmt: skip
    return "\n".join(lines) + "\n"


def build_requires(pyproject_text: str | None) -> list[str]:
    """[build-system].requires of a pyproject.toml (setuptools + wheel when absent)."""
    import tomllib

    if not pyproject_text:
        return list(DEFAULT_BUILD_REQUIRES)
    try:
        data = tomllib.loads(pyproject_text)
    except tomllib.TOMLDecodeError:
        return list(DEFAULT_BUILD_REQUIRES)
    return list(data.get("build-system", {}).get("requires", DEFAULT_BUILD_REQUIRES))


def sdist_pyproject(path: Path) -> str | None:
    import tarfile
    import zipfile

    try:
        if path.name.endswith((".tar.gz", ".tgz")):
            with tarfile.open(path) as tf:
                for m in tf.getmembers():
                    if m.name.count("/") == 1 and m.name.endswith("/pyproject.toml"):
                        f = tf.extractfile(m)
                        return f.read().decode("utf-8", "replace") if f else None
        elif path.suffix == ".zip":
            with zipfile.ZipFile(path) as zf:
                for n in zf.namelist():
                    if n.count("/") == 1 and n.endswith("/pyproject.toml"):
                        return zf.read(n).decode("utf-8", "replace")
    except (OSError, tarfile.TarError, zipfile.BadZipFile):
        pass
    return None


def repo_build_requires(src: Path, reqs_txt: Path, wheelhouse: Path) -> list[str]:
    """Build backends needed offline: the project's own, local path dependencies', and
    those of every sdist this repo pulls from the wheelhouse."""
    out = set()
    pyprojects = [src / "pyproject.toml"]
    names = set()
    for ln in reqs_txt.read_text().splitlines():
        ln = ln.split(";")[0].strip()
        if ln.startswith(("-e ./", "./")):
            pyprojects.append(src / ln.removeprefix("-e ").strip() / "pyproject.toml")
        elif "==" in ln:
            n, v = ln.split("==", 1)
            names.add((n.split("[")[0].strip().lower().replace("_", "-"), v.strip()))
    for pp in pyprojects:
        out.update(build_requires(pp.read_text() if pp.exists() else None))
    for f in wheelhouse.iterdir():
        if f.name.endswith((".tar.gz", ".zip", ".tgz")):
            stem = f.name.removesuffix(".tar.gz").removesuffix(".tgz").removesuffix(".zip")
            n, _, v = stem.rpartition("-")
            if (n.lower().replace("_", "-").replace(".", "-"), v) in {
                (a.replace(".", "-"), b) for a, b in names
            }:
                out.update(build_requires(sdist_pyproject(f)))
    return sorted(out | set(EDITABLE_BUILD_EXTRAS))


def src_tar(root: Path, name: str) -> Path:
    return root / "src" / f"{name}.tar"


def pack_src(root: Path, name: str) -> bool:
    """Replace the checkout tree by one tar (keeps an empty dir as the bind mount point)."""
    tree = root / "src" / name
    if not (tree / ".rg5-checkout").exists():
        return False
    tar = src_tar(root, name)
    part = tar.with_suffix(".tar.part")
    with tarfile.open(part, "w") as tf:
        tf.add(tree, arcname=name)
    part.rename(tar)
    shutil.rmtree(tree)
    tree.mkdir()
    return True


def _untar(tar: Path, dest_parent: Path) -> None:
    with tarfile.open(tar) as tf:
        try:
            tf.extractall(dest_parent, filter="tar")
        except TypeError:  # Python without extraction filters
            tf.extractall(dest_parent)  # our own archive


def unpack_in_place(root: Path, name: str) -> None:
    """Restore src/<name>/ from its tar (for a re-fetch on the login node)."""
    tar, tree = src_tar(root, name), root / "src" / name
    if tar.exists() and not (tree / ".rg5-checkout").exists():
        shutil.rmtree(tree, ignore_errors=True)
        _untar(tar, root / "src")


def materialize(root: Path, name: str, work: Path) -> tuple[Path, list[str]]:
    """Source tree to use for one job, plus the binds that show it at src/<name>/ inside
    the container (so editable installs and coverage paths stay the same everywhere)."""
    tree, tar = root / "src" / name, src_tar(root, name)
    if not tar.exists():
        return tree, []  # loose checkout (trial repos, pilot-era layout)
    dst = work / "src" / name
    if not (dst / ".rg5-checkout").exists():
        shutil.rmtree(dst, ignore_errors=True)
        dst.parent.mkdir(parents=True, exist_ok=True)
        _untar(tar, dst.parent)
    tree.mkdir(parents=True, exist_ok=True)
    return dst, [f"{dst}:{tree}"]


def job_work(root: Path) -> Path:
    """Node-local scratch for a job ($SLURM_TMPDIR), else a dir under the study root."""
    return Path(os.environ.get("SLURM_TMPDIR") or root / "tmp")


def _container(args, sif: Path, script: Path, binds: list) -> list[str]:
    cmd = [args.apptainer, "exec", "--cleanenv"]
    for b in binds:
        cmd += ["-B", str(b)]
    return cmd + [str(sif), "bash", str(script)]


def fetch_one(row, args) -> dict:
    name = repo_dirname(row.full_name)
    src, env = args.root / "src" / name, args.root / "envs" / name
    rec_file = env / "fetch.json"
    if rec_file.exists() and json.loads(rec_file.read_text()).get("fetched"):
        return json.loads(rec_file.read_text())
    env.mkdir(parents=True, exist_ok=True)
    wh = args.root / "wheelhouse"
    wh.mkdir(exist_ok=True)
    log: list[str] = []
    t0 = time.monotonic()
    rec = {"full_name": row.full_name, "python": str(row.python),
           "install_method": row.install_method, "fetched": False}  # fmt: skip
    if not checkout(row, src, log):
        rec["error"] = "checkout"
        return _finish(rec, env, log, t0, "fetch")
    sif = args.root / "base" / f"py{row.python}-{BASE_TAG}.sif"
    script = env / "fetch.sh"
    cache = Path(tempfile.mkdtemp(prefix=f"uv-{name}-"))  # login-node /tmp, not /scratch
    try:
        return _fetch_in(row, args, rec, src, env, wh, sif, script, cache, log, t0)
    finally:
        shutil.rmtree(cache, ignore_errors=True)
        pack_src(args.root, name)


def _fetch_in(row, args, rec, src, env, wh, sif, script, cache, log, t0) -> dict:
    script.write_text(fetch_script(row.install_method, src, env, wh, row.exclude_newer, args.uv,
                                   cache))  # fmt: skip
    binds = [args.root, Path(args.uv).parent, cache]
    if _run(_container(args, sif, script, binds), log, 1800) != 0:
        rec["error"] = "resolve_or_download"
        return _finish(rec, env, log, t0, "fetch")
    breqs = repo_build_requires(src, env / "reqs.txt", wh)
    (env / "reqs.build.txt").write_text("\n".join(breqs) + "\n")
    bscript = env / "fetch_build.sh"
    bscript.write_text(f"set -x\nexport PIP_CACHE_DIR={cache}/pip\npython3 -m pip download --disable-pip-version-check -q "
                       f"--only-binary :all: -d {wh} -r {env / 'reqs.build.txt'}\n")  # fmt: skip
    if _run(_container(args, sif, bscript, binds), log, 900) != 0:
        rec["error"] = "build_backends"
        return _finish(rec, env, log, t0, "fetch")
    rec["fetched"] = True
    rec["n_reqs"] = sum(1 for ln in (env / "reqs.txt").read_text().splitlines()
                        if ln.strip() and not ln.startswith("#"))  # fmt: skip
    rec["build_requires"] = breqs
    return _finish(rec, env, log, t0, "fetch")


def fetch(args) -> None:
    rows = _rows(args)
    with ThreadPoolExecutor(args.jobs) as ex:
        futs = [ex.submit(fetch_one, r, args) for r in rows.itertuples()]
        for fut in as_completed(futs):
            rec = fut.result()
            print(json.dumps({k: rec.get(k) for k in ("full_name", "fetched", "error", "seconds",
                                                       "n_reqs")}), flush=True)  # fmt: skip


def offline_script(method: str, src: Path, env: Path, venv: Path, wheelhouse: Path, uv: str,
                   cache: Path) -> str:  # fmt: skip
    """Compute-node script (inside the base image, no network): install reqs.txt and the
    project from the wheelhouse only."""
    py = f"{venv}/bin/python"
    off = f"--offline --no-index --find-links {wheelhouse}"
    lines = [
        "set -x",
        f"export UV_CACHE_DIR={cache} UV_LINK_MODE=copy UV_PYTHON=/usr/local/bin/python3"
        + " UV_PYTHON_DOWNLOADS=never UV_OFFLINE=1",
        SCM_ENV,
        f"cd {src}",
        f"{uv} venv {venv} || exit 1",
        f"{uv} pip install --python {py} {off} -r {env}/reqs.txt || exit 1",
    ]
    if editable_extras(method):
        lines.append(f'{uv} pip install --python {py} {off} --no-deps -e ".[test,dev]" || exit 1')
    elif "uv-sync" in _parts(method):
        # uv sync installs the project only if it is a package; tolerate a virtual project
        lines.append(f"{uv} pip install --python {py} {off} --no-deps -e . || "
                     "echo 'project not installable; uv would skip it too'")  # fmt: skip
    return "\n".join(lines) + "\n"


def checkout(row, src: Path, log: list[str]) -> bool:
    unpack_in_place(src.parent.parent, src.name)
    if (src / ".rg5-checkout").exists():
        return True
    shutil.rmtree(src, ignore_errors=True)
    src.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://github.com/{row.full_name}"
    ok = _run(["git", "clone", "-q", url, str(src)], log, 900) == 0
    ok = ok and _run(["git", "-C", str(src), "checkout", "-q", row.snapshot_sha], log, 300) == 0
    if ok:
        shutil.rmtree(src / ".git", ignore_errors=True)  # saves thousands of files
        (src / ".rg5-checkout").write_text(row.snapshot_sha)
    return ok


def pack(venv: Path, env: Path, rec: dict, log: list[str]) -> bool:
    sqfs = env / "venv.sqfs"
    sqfs.unlink(missing_ok=True)
    if _run(["mksquashfs", str(venv), str(sqfs), "-no-xattrs", "-comp", "zstd", "-quiet"],
            log, 900):  # fmt: skip
        rec["error"] = "mksquashfs"
        return False
    rec["venv_files"] = sum(1 for _ in venv.rglob("*"))
    shutil.rmtree(venv, ignore_errors=True)
    rec["built"] = True
    rec["sqfs_mb"] = round(sqfs.stat().st_size / 1e6, 1)
    return True


def build_offline(args) -> None:
    rows = _fetched(args)
    todo = [rows[args.index]] if args.index is not None else rows
    work = job_work(args.root)
    for row in todo:
        name = repo_dirname(row.full_name)
        src, env = args.root / "src" / name, args.root / "envs" / name
        if (env / "build.json").exists() and json.loads((env / "build.json").read_text()).get(
            "built"
        ):
            print(f"{row.full_name}: already built", flush=True)
            continue
        log: list[str] = []
        t0 = time.monotonic()
        rec = {"full_name": row.full_name, "repo_id": int(row.repo_id), "sha": row.snapshot_sha,
               "python": str(row.python), "install_method": row.install_method,
               "built": False, "where": "compute"}  # fmt: skip
        venv = work / name / "venv"  # node-local disk: fast, and no files on /scratch
        shutil.rmtree(venv, ignore_errors=True)
        venv.parent.mkdir(parents=True, exist_ok=True)
        script = env / "build.sh"
        script.write_text(offline_script(row.install_method, src, env, venv,
                                         args.root / "wheelhouse", args.uv, work / "uv-cache"))  # fmt: skip
        sif = args.root / "base" / f"py{row.python}-{BASE_TAG}.sif"
        _, src_bind = materialize(args.root, name, work)
        binds = [args.root, work, Path(args.uv).parent, *src_bind]
        if _run(_container(args, sif, script, binds), log, 3600) != 0:
            rec["error"] = "offline_install"
        else:
            pack(venv, env, rec, log)
        rec = _finish(rec, env, log, t0)
        print(json.dumps({k: rec.get(k) for k in ("full_name", "built", "error", "seconds",
                                                   "sqfs_mb")}), flush=True)  # fmt: skip


def _rows(args) -> pd.DataFrame:
    rows = recipes(args.splits.split(","))
    return rows.head(args.limit) if getattr(args, "limit", None) else rows


def _fetched(args) -> list:
    """The array index space for build and coverage: the repos named in --list (one per
    line, in file order; frozen at submit time, so later fetches can't shift indices), else
    the repos fetched OK, in rank order."""
    if getattr(args, "list", None):
        by_name = {r.full_name: r for r in recipes(["train", "dev", "test", "pilot"]).itertuples()}
        names = [ln.strip() for ln in args.list.read_text().splitlines() if ln.strip()]
        return [by_name[n] for n in names]
    return [r for r in _rows(args).itertuples()
            if (p := args.root / "envs" / repo_dirname(r.full_name) / "fetch.json").exists()
            and json.loads(p.read_text()).get("fetched")]  # fmt: skip


def _run(cmd: list[str], log: list[str], timeout: int, cwd: Path | None = None) -> int | None:
    log.append("$ " + " ".join(map(str, cmd)))
    try:
        p = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout,
                           check=False)  # fmt: skip
    except subprocess.TimeoutExpired:
        log.append("TIMEOUT")
        return None
    log.append((p.stdout + p.stderr)[-6000:])
    return p.returncode


def bases(args) -> None:
    pys = sorted(set(recipes(args.splits.split(","))["python"].astype(str)))
    (args.root / "base").mkdir(parents=True, exist_ok=True)
    for py in pys:
        sif = args.root / "base" / f"py{py}-{BASE_TAG}.sif"
        if sif.exists():
            print(f"{sif} exists")
            continue
        log: list[str] = []
        rc = _run(
            [args.apptainer, "build", str(sif), f"docker://python:{py}-{BASE_TAG}"], log, 1800
        )
        print(f"py{py}: rc={rc}")
        if rc:
            print("\n".join(log[-2:]))


def build_one(row, args) -> dict:
    """Fallback: install with network on the login node (the trial-1 path)."""
    name = repo_dirname(row.full_name)
    src, env = args.root / "src" / name, args.root / "envs" / name
    rec_file = env / "build.json"
    if rec_file.exists() and json.loads(rec_file.read_text()).get("built"):
        return json.loads(rec_file.read_text())
    env.mkdir(parents=True, exist_ok=True)
    log: list[str] = []
    t0 = time.monotonic()
    rec = {"full_name": row.full_name, "repo_id": int(row.repo_id), "sha": row.snapshot_sha,
           "python": str(row.python), "install_method": row.install_method, "built": False,
           "where": "login"}  # fmt: skip
    if not checkout(row, src, log):
        rec["error"] = "checkout"
        return _finish(rec, env, log, t0)
    venv = env / "venv"
    shutil.rmtree(venv, ignore_errors=True)
    script = env / "install.sh"
    script.write_text(install_script(row.install_method, src, venv, row.exclude_newer, args.uv,
                                     args.root / "uv-cache"))  # fmt: skip
    sif = args.root / "base" / f"py{row.python}-{BASE_TAG}.sif"
    if _run(_container(args, sif, script, [args.root, Path(args.uv).parent]), log, 1800) != 0:
        rec["error"] = "install"
        return _finish(rec, env, log, t0)
    pack(venv, env, rec, log)
    pack_src(args.root, name)
    return _finish(rec, env, log, t0)


def _finish(rec: dict, env: Path, log: list[str], t0: float, step: str = "build") -> dict:
    rec["seconds"] = round(time.monotonic() - t0)
    (env / f"{step}.log").write_text("\n".join(log))
    (env / f"{step}.json").write_text(json.dumps(rec, indent=1))
    return rec


def build_login(args) -> None:
    rows = _rows(args)
    if args.only_failed:

        def failed(r):
            p = args.root / "envs" / repo_dirname(r.full_name) / "build.json"
            return p.exists() and not json.loads(p.read_text()).get("built")

        rows = rows[[failed(r) for r in rows.itertuples()]]
    with ThreadPoolExecutor(args.jobs) as ex:
        futs = [ex.submit(build_one, r, args) for r in rows.itertuples()]
        for fut in as_completed(futs):  # print each repo as it finishes, not in rank order
            rec = fut.result()
            print(json.dumps({k: rec.get(k) for k in ("full_name", "built", "error", "seconds",
                                                       "sqfs_mb")}), flush=True)  # fmt: skip


def fresh_home(root: Path, name: str) -> Path:
    """Empty writable HOME for one run (some suites write ~/.config); the caller's real home
    is not mounted under --containall, and Apptainer refuses HOME via --env."""
    home = root / "envs" / name / "home"
    shutil.rmtree(home, ignore_errors=True)
    home.mkdir(parents=True)
    return home


def pytest_in_container(root: Path, name: str, python: str, pytest_args: list[str],
                        apptainer: str = "apptainer", home: Path | None = None,
                        binds: list[str] = ()) -> list[str]:  # fmt: skip
    """Offline pytest command for one repo: venv.sqfs mounted at /opt/venv, the study root
    bound at its own path (editable installs point into src/), no network, no host env,
    HOME at /home/rg5 (backed by `home`, default envs/<name>/home; see fresh_home)."""
    src, env = root / "src" / name, root / "envs" / name
    home = home or env / "home"
    return [apptainer, "exec", "--cleanenv", "--containall", "--home", f"{home}:/home/rg5",
            "-B", str(root), *[a for b in binds for a in ("-B", b)],
            "-B", f"{env / 'venv.sqfs'}:/opt/venv:image-src=/",
            "--pwd", str(src), "--env", "PYTHONDONTWRITEBYTECODE=1",
            str(root / "base" / f"py{python}-{BASE_TAG}.sif"),
            "/opt/venv/bin/python", "-m", "pytest", "-q", "-p", "no:cacheprovider",
            *pytest_args]  # fmt: skip


class Container:
    """Offline pytest runner for one main-study repo (used by rg5.evaluate.run_tests)."""

    def __init__(self, root: Path, name: str, python: str, apptainer: str = "apptainer",
                 work: Path | None = None):  # fmt: skip
        self.root, self.name, self.python, self.apptainer = root, name, python, apptainer
        # host-side tree that evaluate_one splices code into; shown at src/<name> in-container
        self.src, self.binds = materialize(root, name, work or job_work(root))
        # the same tree as seen inside the container (the bind target): use it for any path
        # passed to pytest, e.g. --rootdir
        self.inner_src = root / "src" / name

    @classmethod
    def for_repo(cls, root: Path, full_name: str, apptainer: str = "apptainer") -> Container:
        name = repo_dirname(full_name)
        rec = json.loads((root / "envs" / name / "build.json").read_text())
        return cls(root, name, rec["python"], apptainer)

    def tmp_dir(self) -> Path:
        d = self.root / "envs" / self.name / "tmp"  # under the bound root, seen in-container
        d.mkdir(exist_ok=True)
        return d

    def pytest(self, args: list[str]) -> list[str]:
        home = fresh_home(self.root, self.name)
        return pytest_in_container(self.root, self.name, self.python, args, self.apptainer, home,
                                   self.binds)  # fmt: skip


def _dotted(node_id: str) -> str:
    path, _, rest = node_id.partition("::")
    return ".".join([*Path(path.removesuffix(".py")).parts, *rest.split("::")])


def failing_tests(junit: Path) -> set[str]:
    """Failed/errored tests of the coverage run, as dotted 'module.Class.test' strings."""
    from rg5.evaluate import parse_junit

    return {f["test"].replace("::", ".") for f in parse_junit(junit)}


def is_failing(node_id: str, failing: set[str]) -> bool:
    """JUnit names tests by dotted classname, pytest by path node id, and the two can differ
    in their leading package parts; match on a dot-bounded suffix either way."""
    if not failing:
        return False
    d = _dotted(node_id)
    return any(f == d or f.endswith("." + d) or d.endswith("." + f) for f in failing)


def write_candidates(root: Path, row, src: Path) -> int:
    """Targets covered by at least one test, from envs/<name>/.coverage (or an older coverage.json)."""
    from rg5.data.targets import extract_repo, to_records

    name = repo_dirname(row.full_name)
    env = root / "envs" / name
    # the SQLite data file reads file by file; the JSON report can be tens of GB
    cov = env / ".coverage" if (env / ".coverage").exists() else env / "coverage.json"
    if not cov.exists():
        return 0
    ts = extract_repo(src, row.full_name, int(row.repo_id), row.snapshot_sha, cov)
    failing = failing_tests(root / "envs" / name / "junit.xml")
    recs = []
    for t in to_records(ts):
        # like RealEval's map: only tests that pass with the original code count
        t["covering_tests"] = [x for x in t["covering_tests"] if not is_failing(x, failing)]
        if t["covering_tests"]:
            recs.append(t)
    (root / "candidates").mkdir(exist_ok=True)
    with (root / "candidates" / f"{name}.jsonl").open("w") as f:
        for t in recs:
            f.write(json.dumps(t) + "\n")
    return len(recs)


def extract(args) -> None:
    """Re-derive candidates from existing coverage data (no test rerun)."""
    rows = _fetched(args)
    todo = [rows[args.index]] if args.index is not None else rows
    work = job_work(args.root)
    for row in todo:
        name = repo_dirname(row.full_name)
        run_file = args.root / "envs" / name / "coverage_run.json"
        env = args.root / "envs" / name
        if not ((env / ".coverage").exists() or (env / "coverage.json").exists()):
            continue
        real, _ = materialize(args.root, name, work)
        n = write_candidates(args.root, row, real)
        if run_file.exists():
            rec = json.loads(run_file.read_text())
            rec["candidates"] = n
            run_file.write_text(json.dumps(rec, indent=1))
        if real != args.root / "src" / name:
            shutil.rmtree(real, ignore_errors=True)
        print(json.dumps({"full_name": row.full_name, "candidates": n}), flush=True)


def pack_all(args) -> None:
    """Pack every loose checkout under src/ into a tar; drop incomplete clones."""
    dirs = [d for d in sorted((args.root / "src").iterdir()) if d.is_dir()]

    def one(d: Path) -> str:
        if (d / ".rg5-checkout").exists():
            return f"{d.name}: packed" if pack_src(args.root, d.name) else f"{d.name}: kept"
        if any(d.iterdir()) and not src_tar(args.root, d.name).exists():
            shutil.rmtree(d)  # incomplete clone
            d.mkdir()
            return f"{d.name}: removed incomplete clone"
        return f"{d.name}: empty"

    with ThreadPoolExecutor(args.jobs) as ex:
        for msg in ex.map(one, dirs):
            if not msg.endswith("empty"):
                print(msg, flush=True)


def coverage(args) -> None:
    rows = _fetched(args)
    todo = [rows[args.index]] if args.index is not None else rows
    for row in todo:
        name = repo_dirname(row.full_name)
        src, env = args.root / "src" / name, args.root / "envs" / name
        if not (env / "venv.sqfs").exists():
            print(json.dumps({"full_name": row.full_name, "skipped": "not built"}), flush=True)
            continue
        real, src_bind = materialize(args.root, name, job_work(args.root))
        rc_file = env / ".coveragerc"
        rc_file.write_text(COVERAGERC.format(data_file=env / ".coverage", src=src))
        log: list[str] = []
        t0 = time.monotonic()
        fresh_home(args.root, name)
        for f in ("coverage.json", ".coverage", "junit.xml"):
            (env / f).unlink(missing_ok=True)
        code = _run(pytest_in_container(args.root, name, str(row.python), [
            f"--timeout={args.test_timeout}", f"--junitxml={env / 'junit.xml'}",
            f"--cov={src}", f"--cov-config={rc_file}", "--cov-context=test",
            "--cov-report="], args.apptainer,
            binds=src_bind), log, args.timeout)  # fmt: skip
        rec = {"full_name": row.full_name, "pytest_exit": code,
               "outcome": outcome(code, timed_out=code is None),
               "seconds": round(time.monotonic() - t0)}  # fmt: skip
        (env / "coverage.log").write_text("\n".join(log))
        rec["candidates"] = write_candidates(args.root, row, real)
        (env / "coverage_run.json").write_text(json.dumps(rec, indent=1))
        print(json.dumps(rec), flush=True)


def count(args) -> None:
    rows = _fetched(args)
    if args.write:
        args.write.parent.mkdir(parents=True, exist_ok=True)
        args.write.write_text("".join(r.full_name + "\n" for r in rows))
    print(len(rows))


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m rg5.data.envs")
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("bases", "fetch", "build", "build-login", "coverage", "extract", "count",
                 "pack-src"):  # fmt: skip
        s = sub.add_parser(name)
        s.add_argument("--root", type=Path, default=default_root())
        s.add_argument("--splits", default="test,dev")
        s.add_argument("--apptainer", default="apptainer")
        s.add_argument("--limit", type=int, help="only the first N repos by rank")
        s.add_argument("--uv", default=os.environ.get("RG5_UV", "uv"),
                       help="path to the uv binary, bound into the image")  # fmt: skip
        if name in ("fetch", "build-login", "pack-src"):
            s.add_argument("--jobs", type=int, default=4)
        if name == "build-login":
            s.add_argument("--only-failed", action="store_true")
        if name in ("build", "coverage", "extract", "count"):
            s.add_argument(
                "--list", type=Path, help="file of repo names: the frozen array index space"
            )
        if name == "count":
            s.add_argument(
                "--write", type=Path, help="write the fetched repo names here (pass it as --list)"
            )
        if name in ("build", "coverage", "extract"):
            s.add_argument("--index", type=int, help="array index into the fetched repos")
        if name == "coverage":
            s.add_argument("--timeout", type=int, default=3600, help="whole suite, seconds")
            s.add_argument("--test-timeout", type=int, default=120,
                           help="per test (pytest-timeout), so one hung fixture can't eat the suite")  # fmt: skip
    args = p.parse_args(argv)
    args.root = args.root.resolve()
    uv = shutil.which(args.uv)
    if args.cmd in ("fetch", "build", "build-login") and not uv:
        p.error(f"uv not found: {args.uv!r} (set RG5_UV to the uv binary's absolute path)")
    args.uv = str(Path(uv).resolve()) if uv else args.uv  # its directory is bound into the image
    cmds = {"bases": bases, "fetch": fetch, "build": build_offline, "build-login": build_login,
            "coverage": coverage, "extract": extract, "pack-src": pack_all,
            "count": count}  # fmt: skip
    cmds[args.cmd](args)


if __name__ == "__main__":
    main()
