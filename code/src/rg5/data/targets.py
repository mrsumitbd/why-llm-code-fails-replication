"""Extract skeleton-completion targets (functions/methods and whole classes) from a repo.

A target is a non-test function, method or class whose body is executed by at least one
test of the repo's own suite (from the pytest-cov per-test coverage map). For each target we
keep the ground truth, the skeleton the model sees, the file with the target cut out (the
in-file context), the tests that cover it, and a dependency count used for the
few/many-dependency strata.

target_id = sha1(repo_id, snapshot_sha, file, qualname)[:16], stable across reruns.
"""

from __future__ import annotations

import ast
import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

SKIP_DIRS = {
    "tests", "test", "testing", "docs", "doc", "examples", "example", "benchmarks",
    "build", "dist", ".git", ".venv", "venv", "node_modules", "migrations",
}  # fmt: skip

FN_MIN_STMTS, FN_MIN_LINES, FN_MAX_LINES = 2, 3, 60
CLS_MIN_METHODS, CLS_MAX_LINES = 2, 150


@dataclass
class Target:
    target_id: str
    repo: str
    snapshot_sha: str
    file: str
    qualname: str
    kind: str  # "function" | "method" | "class"
    granularity: str  # "function" (functions + methods) | "class"
    start_line: int  # first line incl. decorators, 1-based
    end_line: int
    indent: str
    has_docstring: bool
    n_lines: int
    n_deps: int
    deps: list[str] = field(default_factory=list)
    covering_tests: list[str] = field(default_factory=list)
    skeleton: str = ""
    ground_truth: str = ""
    context: str = ""  # the file with this target replaced by a marker line


def target_id(repo_id: int | str, sha: str, file: str, qualname: str) -> str:
    return hashlib.sha1(f"{repo_id}|{sha}|{file}|{qualname}".encode()).hexdigest()[:16]


def is_test_path(rel: Path) -> bool:
    parts = set(rel.parts[:-1])
    name = rel.name
    return (
        bool(parts & SKIP_DIRS)
        or name.startswith("test_")
        or name.endswith("_test.py")
        or name in {"conftest.py", "setup.py", "noxfile.py"}
    )


def _docstring_node(node) -> ast.Expr | None:
    if node.body and isinstance(node.body[0], ast.Expr):
        v = node.body[0].value
        if isinstance(v, ast.Constant) and isinstance(v.value, str):
            return node.body[0]
    return None


def _start(node) -> int:
    return min([node.lineno] + [d.lineno for d in node.decorator_list])


def _is_trivial(fn) -> bool:
    body = fn.body[1:] if _docstring_node(fn) else fn.body
    if len(body) < FN_MIN_STMTS:
        return True
    for d in fn.decorator_list:
        name = ast.unparse(d)
        if "overload" in name or "abstractmethod" in name:
            return True
    return False


def _body_lines(node) -> set[int]:
    """Lines of the body after the docstring (what the model has to write)."""
    doc = _docstring_node(node)
    first = doc.end_lineno + 1 if doc else node.body[0].lineno
    return set(range(first, node.end_lineno + 1))


def _signature_text(lines: list[str], node) -> str:
    """Decorators + def/class header + docstring, verbatim from the source."""
    doc = _docstring_node(node)
    header_end = doc.end_lineno if doc else node.body[0].lineno - 1
    if header_end < node.lineno:  # one-line body on the def line; fall back to unparse
        return ""
    return "\n".join(lines[_start(node) - 1 : header_end]) + "\n"


def _class_skeleton(lines: list[str], cls: ast.ClassDef) -> str:
    """Class header + docstring + each method's signature and docstring, bodies removed."""
    out = [_signature_text(lines, cls).rstrip("\n")]
    if not out[0]:
        return ""
    for item in cls.body:
        if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
            sig = _signature_text(lines, item).rstrip("\n")
            if not sig:
                return ""
            indent = " " * (item.col_offset + 4)
            out += ["", sig, f"{indent}..."]
        elif isinstance(item, (ast.Assign, ast.AnnAssign)):
            out.append("\n".join(lines[item.lineno - 1 : item.end_lineno]))
    return "\n".join(out) + "\n"


def _local_packages(repo: Path) -> set[str]:
    pkgs = set()
    for base in (repo, repo / "src"):
        if not base.is_dir():
            continue
        for p in base.iterdir():
            if p.is_dir() and (p / "__init__.py").exists():
                pkgs.add(p.name)
            elif p.suffix == ".py":
                pkgs.add(p.stem)
    return pkgs


def _module_symbols(tree: ast.Module, local_pkgs: set[str]) -> set[str]:
    """Names defined at module level or imported from repo-local modules."""
    names = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            for t in node.targets if isinstance(node, ast.Assign) else [node.target]:
                if isinstance(t, ast.Name):
                    names.add(t.id)
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if node.level > 0 or mod.split(".")[0] in local_pkgs:
                names.update(a.asname or a.name for a in node.names)
        elif isinstance(node, ast.Import):
            for a in node.names:
                if a.name.split(".")[0] in local_pkgs:
                    names.add(a.asname or a.name.split(".")[0])
    return names


def dependencies(node, module_syms: set[str]) -> list[str]:
    """Repo-internal symbols the ground truth uses: module-level/imported repo names and
    self.<attr> accesses. This is the dependency count behind the few/many strata."""
    deps = set()
    for n in ast.walk(node):
        if isinstance(n, ast.Name) and n.id in module_syms and n.id != getattr(node, "name", None):
            deps.add(n.id)
        elif (
            isinstance(n, ast.Attribute)
            and isinstance(n.value, ast.Name)
            and n.value.id in ("self", "cls")
        ):
            deps.add(f"self.{n.attr}")
    return sorted(deps)


def _repo_relative(node_id: str, repo: Path) -> str:
    """pytest node ids are relative to pytest's rootdir, which can sit above the repo
    when the repo has no pytest config; strip leading parts until the path is in the repo."""
    path, sep, rest = node_id.partition("::")
    parts = Path(path).parts
    for i in range(len(parts)):
        if (repo / Path(*parts[i:])).exists():
            return str(Path(*parts[i:])) + sep + rest
    return node_id


def _covering(cov_file: dict | None, lines: set[int], repo: Path) -> list[str]:
    if not cov_file:
        return []
    tests = set()
    for ln in lines:
        for ctx in cov_file["contexts"].get(str(ln), []):
            if ctx:
                tests.add(_repo_relative(ctx.rsplit("|", 1)[0], repo))
    return sorted(tests)


def extract_file(
    repo: Path, rel: Path, repo_name: str, repo_id, sha: str, cov: dict, local_pkgs: set[str]
) -> list[Target]:
    text = (repo / rel).read_text(encoding="utf-8", errors="replace")
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return []
    lines = text.splitlines()
    syms = _module_symbols(tree, local_pkgs)
    cov_file = cov.get(str(rel)) or cov.get(str((repo / rel).resolve()))
    out: list[Target] = []

    def make(node, qual: str, kind: str, skeleton: str) -> Target | None:
        if not skeleton:
            return None
        start, end = _start(node), node.end_lineno
        body = _body_lines(node)
        tests = _covering(cov_file, body, repo)
        if not tests:
            return None
        indent = lines[node.lineno - 1][: node.col_offset]
        marker = f"{indent}# <<< {kind} `{qual}` goes here >>>"
        ctx = "\n".join(lines[: start - 1] + [marker] + lines[end:]) + "\n"
        deps = dependencies(node, syms)
        return Target(
            target_id=target_id(repo_id, sha, str(rel), qual),
            repo=repo_name, snapshot_sha=sha, file=str(rel), qualname=qual, kind=kind,
            granularity="class" if kind == "class" else "function",
            start_line=start, end_line=end, indent=indent,
            has_docstring=_docstring_node(node) is not None, n_lines=end - start + 1,
            n_deps=len(deps), deps=deps, covering_tests=tests, skeleton=skeleton,
            ground_truth="\n".join(lines[start - 1 : end]) + "\n", context=ctx,
        )  # fmt: skip

    def fn_ok(fn) -> bool:
        n = fn.end_lineno - _start(fn) + 1
        return not _is_trivial(fn) and FN_MIN_LINES <= n <= FN_MAX_LINES

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and fn_ok(node):
            t = make(node, node.name, "function", _signature_text(lines, node))
            if t:
                out.append(t)
        elif isinstance(node, ast.ClassDef):
            methods = [
                m for m in node.body if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef))
            ]
            for m in methods:
                if fn_ok(m):
                    t = make(m, f"{node.name}.{m.name}", "method", _signature_text(lines, m))
                    if t:
                        out.append(t)
            n = node.end_lineno - _start(node) + 1
            nontrivial = [m for m in methods if not _is_trivial(m)]
            if len(nontrivial) >= CLS_MIN_METHODS and n <= CLS_MAX_LINES:
                t = make(node, node.name, "class", _class_skeleton(lines, node))
                if t:
                    out.append(t)
    return out


def _numbits_to_nums(numbits: bytes) -> list[int]:
    """coverage.py's line-number bitmap (bit i of byte b = line 8*b + i)."""
    return [i * 8 + j for i, byte in enumerate(numbits) if byte for j in range(8) if byte >> j & 1]


class CoverageDB:
    """Per-test contexts read file by file from coverage.py's SQLite data file, instead of the
    JSON report (which lists every test on every line and reached 30 GB for some repos).
    `get(rel_path)` returns {"contexts": {"<line>": [context, ...]}} like the JSON report."""

    def __init__(self, path: Path, repo: Path):
        import sqlite3

        self.db = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        self.ctx = dict(self.db.execute("select id, context from context"))
        self.files: dict[str, int] = {}
        for fid, fpath in self.db.execute("select id, path from file"):
            parts = Path(fpath).parts
            for i in range(1, len(parts)):  # longest relative suffix that exists in the repo
                rel = Path(*parts[i:])
                if (repo / rel).is_file():
                    self.files[str(rel)] = fid
                    break

    def get(self, key: str):
        fid = self.files.get(key)
        if fid is None:
            return None
        lines: dict[str, list[str]] = {}
        rows = self.db.execute(
            "select context_id, numbits from line_bits where file_id = ?", (fid,)
        )
        for cid, bits in rows:
            name = self.ctx.get(cid, "")
            for ln in _numbits_to_nums(bits):
                lines.setdefault(str(ln), []).append(name)
        return {"contexts": lines}


def load_coverage(path: Path, repo: Path):
    if not path.exists():
        return {}
    if path.suffix == ".json":
        return json.loads(path.read_text())["files"]
    return CoverageDB(path, repo)


def extract_repo(
    repo: Path, repo_name: str, repo_id, sha: str, coverage_file: Path
) -> list[Target]:
    """coverage_file: coverage.py's SQLite data file (preferred) or its JSON report."""
    cov = load_coverage(coverage_file, repo)
    local = _local_packages(repo)
    targets = []
    for f in sorted(repo.rglob("*.py")):
        rel = f.relative_to(repo)
        if is_test_path(rel) or any(p.startswith(".") for p in rel.parts):
            continue
        targets += extract_file(repo, rel, repo_name, repo_id, sha, cov, local)
    return targets


def to_records(targets: list[Target]) -> list[dict]:
    return [asdict(t) for t in targets]
