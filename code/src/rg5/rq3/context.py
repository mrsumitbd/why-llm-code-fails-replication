"""RQ3 context segments: RAG, CAG, KAG, oracle and noise for one target.

Agreed with Sumit (2026-11-17). Every condition keeps the target's original prompt (the
file window of the "none" condition) unchanged and adds one or more segments in front of
it. Each segment has the same character budget, so a difference between segments is not a
difference in amount. Segments are built only from what the model could know without the
answer: the skeleton, the file with the target cut out, and the repository snapshot with
the target's own span removed. The target's dependencies (`deps`, read from the ground
truth) are used only by the oracle segment.

- RAG  (retrieved code): the repository's non-test code cut into top-level definitions
        (and 40-line windows for module-level code), ranked by BM25 against the skeleton,
        best first. The target's own file is excluded (it is already in the prompt).
- CAG  (surrounding repository): whole files structurally related to the target's file:
        repository modules it imports (in import order), then modules that import it,
        then the other files of its directory and of the parent directory.
- KAG  (repository knowledge graph): a serialised graph of the repository entities the
        target's file and skeleton refer to: classes with bases, attributes (including
        `self.x` set in methods), method signatures and first docstring lines; module
        functions with signatures; and `calls` / `inherits` edges. After the entities the
        file refers to, the rest of the repository follows, most relevant to the skeleton
        first (BM25 on name and docstring), so KAG fills the same budget as RAG and CAG.
- oracle: the definitions of the target's own dependencies (upper bound on information).
- noise:  code from a different test/dev repository, cut to a requested length.

Leakage control: any chunk that contains at least half of the ground truth's non-trivial
lines is dropped (copies of the target elsewhere in the repository), and the count is
recorded. Test files (tests/, test_*.py, *_test.py, conftest.py) are never used.

Each segment is a block of Python with a header comment, so attention to it can be
measured per segment (char spans are returned by `assemble`).

    python -m rg5.rq3.context build --targets study/targets_dev.jsonl \
        --src $RG5_WORK/study/src --out $RG5_WORK/rq3/contexts_dev.jsonl
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import re
import tarfile
import textwrap
from collections import Counter
from functools import lru_cache
from pathlib import Path

BUDGET = 8_000  # characters per segment (about 2,500 tokens of Python)
SEGMENTS = ("kag", "cag", "rag")  # order in combined prompts: furthest from the target first
HEADERS = {
    "kag": "# ===== Repository API (knowledge graph) =====",
    "cag": "# ===== Related files =====",
    "rag": "# ===== Retrieved code =====",
    "oracle": "# ===== Definitions used by the target =====",
    "noise": "# ===== Other code =====",
}
FILE_HEADER = "# ===== Target file ====="
SKIP_PARTS = {".venv", "venv", "site-packages", "node_modules", ".git", "build", "dist"}
WINDOW = 40


# ----------------------------------------------------------------------------- sources


def is_test(rel: str) -> bool:
    parts = rel.split("/")
    name = parts[-1]
    return (
        any(p in ("tests", "test", "testing") for p in parts[:-1])
        or name.startswith("test_")
        or name.endswith("_test.py")
        or name == "conftest.py"
    )


def _keep(rel: str) -> bool:
    return rel.endswith(".py") and not is_test(rel) and not (set(rel.split("/")) & SKIP_PARTS)


def read_sources(src: Path) -> dict[str, str]:
    """rel path -> text for every non-test .py file of a repository snapshot, from a
    checkout tar (first path component dropped, as rg5.rq2.patching) or a directory."""
    out = {}
    if src.is_dir():
        for p in sorted(src.rglob("*.py")):
            rel = p.relative_to(src).as_posix()
            if _keep(rel) and p.is_file():
                out[rel] = p.read_text("utf-8", errors="replace")
        return out
    with tarfile.open(src) as tf:
        for mem in tf:
            if not mem.isfile():
                continue
            parts = Path(mem.name).parts
            rel = "/".join(parts[1:]) if len(parts) > 1 else parts[0]
            if not _keep(rel):
                continue
            f = tf.extractfile(mem)
            if f is not None:
                out[rel] = f.read().decode("utf-8", errors="replace")
    return dict(sorted(out.items()))


def without_target(sources: dict[str, str], target: dict) -> dict[str, str]:
    """The snapshot with the target cut out of its own file (the prompt's version of it)."""
    out = dict(sources)
    out[target["file"]] = "\n".join(
        ln for ln in target["context"].splitlines() if not ln.lstrip().startswith("# <<< ")
    )
    return out


def _sig_lines(code: str) -> set[str]:
    return {s for ln in code.splitlines() if len(s := ln.strip()) > 12 and not s.startswith("#")}


def leaks(chunk: str, gt_lines: set[str]) -> bool:
    """True if the chunk holds at least half of the ground truth's non-trivial lines."""
    if not gt_lines:
        return False
    return len(gt_lines & _sig_lines(chunk)) >= 0.5 * len(gt_lines)


# ----------------------------------------------------------------------------- helpers


def bare(dep: str) -> str:
    """`self.x` -> `x` (a dependency's name as it appears in code)."""
    return dep.split(".")[-1]


def module_name(rel: str) -> str:
    p = rel[:-3].split("/")
    if p[-1] == "__init__":
        p = p[:-1]
    if p and p[0] == "src":
        p = p[1:]
    return ".".join(p)


@lru_cache(maxsize=4096)
def _parse(text: str):
    try:
        return ast.parse(text)
    except (SyntaxError, ValueError):
        return None


def _resolve(mod: str, by_mod: dict[str, str]) -> str | None:
    """The repository file of a dotted module name; matches suffixes too (packages that are
    imported by their own name from a sub-directory)."""
    if mod in by_mod:
        return by_mod[mod]
    for m, rel in by_mod.items():
        if m.endswith("." + mod):
            return rel
    return None


_IMPORTS: dict = {}


def imports_of(rel: str, tree, by_mod: dict[str, str]) -> list[tuple[str, list[str]]]:
    key = (rel, id(tree), len(by_mod))
    if key not in _IMPORTS:
        _IMPORTS[key] = _imports_of(rel, tree, by_mod)
    return _IMPORTS[key]


def _imports_of(rel: str, tree, by_mod: dict[str, str]) -> list[tuple[str, list[str]]]:
    """[(repository file, imported names)] for the repository-internal imports of a file,
    in source order."""
    if tree is None:
        return []
    pkg = module_name(rel).split(".")
    if not rel.endswith("__init__.py"):
        pkg = pkg[:-1]
    out: dict[str, list[str]] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                r = _resolve(a.name, by_mod)
                if r:
                    out.setdefault(r, [])
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if node.level:
                up = pkg[: len(pkg) - (node.level - 1)] if node.level > 1 else pkg
                base = ".".join([*up, base] if base else up)
            for a in node.names:
                r = _resolve(f"{base}.{a.name}", by_mod)  # `from pkg import module`
                if r:
                    out.setdefault(r, [])
                    continue
                r = _resolve(base, by_mod)
                if r:
                    out.setdefault(r, []).append(a.name)
    order = {r: i for i, r in enumerate(out)}
    return sorted(out.items(), key=lambda kv: order[kv[0]])


def _cut(text: str, budget: int) -> str:
    """Whole lines from the top until the budget is spent."""
    keep, used = [], 0
    for ln in text.splitlines():
        if used + len(ln) + 1 > budget:
            break
        keep.append(ln)
        used += len(ln) + 1
    return "\n".join(keep)


def _fill(pieces: list[str], budget: int) -> str:
    """Concatenate pieces (each kept whole) until the budget is spent; the first piece is cut
    to the budget if it is longer on its own."""
    out, used = [], 0
    for p in pieces:
        if used + len(p) + 1 > budget:
            if not out:
                out.append(_cut(p, budget))
            continue
        out.append(p)
        used += len(p) + 1
    return "\n".join(out)


# ----------------------------------------------------------------------------- RAG

_TOK = re.compile(r"[A-Za-z][a-z]+|[A-Z]+(?![a-z])|\d+")


@lru_cache(maxsize=65536)
def _terms(text: str) -> tuple[str, ...]:
    return tuple(t.lower() for t in _TOK.findall(text) if len(t) > 1)


def terms(text: str) -> list[str]:
    """Lower-cased sub-tokens of identifiers and words (snake and camel case split)."""
    return list(_terms(text))


@lru_cache(maxsize=4096)
def chunks(rel: str, text: str) -> list[tuple[str, str]]:
    """(label, code) for each top-level def/class of a file, and 40-line windows over the
    module-level code between them."""
    lines = text.splitlines()
    tree = _parse(text)
    if tree is None:
        return [(f"{rel}:{i + 1}", "\n".join(lines[i : i + WINDOW]))
                for i in range(0, len(lines), WINDOW)]  # fmt: skip
    out, covered = [], set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            a = min([node.lineno, *(d.lineno for d in node.decorator_list)]) - 1
            b = node.end_lineno or node.lineno
            out.append((f"{rel}:{a + 1}-{b}", "\n".join(lines[a:b])))
            covered.update(range(a, b))
    rest = [i for i in range(len(lines)) if i not in covered and lines[i].strip()]
    for k in range(0, len(rest), WINDOW):
        idx = rest[k : k + WINDOW]
        code = "\n".join(lines[i] for i in idx)
        if len(code.strip()) > 40:
            out.append((f"{rel}:{idx[0] + 1}-{idx[-1] + 1}", code))
    return out


def bm25(query: list[str], docs: list[list[str]], k1: float = 1.5, b: float = 0.75) -> list[float]:
    n = len(docs)
    if not n:
        return []
    avg = sum(len(d) for d in docs) / n or 1.0
    df = Counter(t for d in docs for t in set(d))
    q = Counter(query)
    scores = []
    for d in docs:
        tf, dl, s = Counter(d), len(d), 0.0
        for t, qn in q.items():
            if t not in tf:
                continue
            idf = math.log(1 + (n - df[t] + 0.5) / (df[t] + 0.5))
            s += qn * idf * tf[t] * (k1 + 1) / (tf[t] + k1 * (1 - b + b * dl / avg))
        scores.append(s)
    return scores


def rag(target: dict, sources: dict[str, str], gt: set[str], budget: int, stats: dict) -> str:
    cand = [(lab, code) for rel, text in sources.items() if rel != target["file"]
            for lab, code in chunks(rel, text)]  # fmt: skip
    kept = []
    for lab, code in cand:
        if leaks(code, gt):
            stats["rag_leak_dropped"] = stats.get("rag_leak_dropped", 0) + 1
        else:
            kept.append((lab, code))
    scores = bm25(terms(target["skeleton"]), [terms(c) for _, c in kept])
    ranked = sorted(zip(scores, range(len(kept))), key=lambda s: (-s[0], s[1]))
    pieces = [f"# --- {kept[i][0]} ---\n{kept[i][1]}" for s, i in ranked if s > 0]
    return _fill(pieces, budget)


# ----------------------------------------------------------------------------- CAG


def cag(target: dict, sources: dict[str, str], gt: set[str], budget: int, stats: dict) -> str:
    by_mod = {module_name(r): r for r in sources}
    me = target["file"]
    imported = [r for r, _ in imports_of(me, _parse(sources[me]), by_mod) if r != me]
    importers = [r for r in sources if r != me and r not in imported
                 and any(i == me for i, _ in imports_of(r, _parse(sources[r]), by_mod))]  # fmt: skip
    # then the neighbourhood: same directory, then the parent directory, by name
    d = me.rsplit("/", 1)[0] if "/" in me else ""
    up = d.rsplit("/", 1)[0] if "/" in d else ""
    taken = set(imported) | set(importers) | {me}

    def in_dir(r, x):
        return (r.rsplit("/", 1)[0] if "/" in r else "") == x

    near = [r for r in sources if r not in taken and in_dir(r, d)]
    near += [r for r in sources if r not in taken and r not in near and d and in_dir(r, up)]
    pieces = []
    for r in imported + importers + near:
        if leaks(sources[r], gt):
            stats["cag_leak_dropped"] = stats.get("cag_leak_dropped", 0) + 1
            continue
        pieces.append(f"# --- {r} ---\n{sources[r].rstrip()}")
    return _fill(pieces, budget)


# ----------------------------------------------------------------------------- KAG


def _args(fn) -> str:
    try:
        return ast.unparse(fn.args)
    except Exception:  # noqa: BLE001
        return "..."


def _sig(fn) -> str:
    ret = f" -> {ast.unparse(fn.returns)}" if fn.returns is not None else ""
    pre = "async def" if isinstance(fn, ast.AsyncFunctionDef) else "def"
    return f"{pre} {fn.name}({_args(fn)}){ret}"


def _doc1(node) -> str:
    d = ast.get_docstring(node)
    return f"  # {d.strip().splitlines()[0][:100]}" if d and d.strip() else ""


def _calls(fn) -> list[str]:
    out = []
    for n in ast.walk(fn):
        if isinstance(n, ast.Call):
            f = n.func
            name = f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", None)
            if name and name not in out:
                out.append(name)
    return out


def _self_attrs(cls) -> list[str]:
    out = []
    for n in ast.walk(cls):
        if isinstance(n, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            tgts = n.targets if isinstance(n, ast.Assign) else [n.target]
            for t in tgts:
                if (isinstance(t, ast.Attribute) and isinstance(t.value, ast.Name)
                        and t.value.id == "self" and t.attr not in out):  # fmt: skip
                    out.append(t.attr)
    for n in cls.body:  # class-level fields (dataclasses, pydantic, enums)
        if isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name):
            out.append(n.target.id) if n.target.id not in out else None
        elif isinstance(n, ast.Assign):
            for t in n.targets:
                if isinstance(t, ast.Name) and t.id not in out:
                    out.append(t.id)
    return out


def entity_lines(node, known: set[str]) -> list[str]:
    """Serialised knowledge about one class or function, with its edges."""
    if isinstance(node, ast.ClassDef):
        bases = [ast.unparse(b) for b in node.bases]
        out = [f"class {node.name}" + (f"({', '.join(bases)})" if bases else "") + _doc1(node)]
        attrs = _self_attrs(node)
        if attrs:
            out.append(f"    attributes: {', '.join(attrs)}")
        for m in node.body:
            if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef)):
                deco = [ast.unparse(d) for d in m.decorator_list]
                tag = " [property]" if "property" in deco else ""
                out.append(f"    {_sig(m)}{tag}{_doc1(m)}")
                calls = [c for c in _calls(m) if c in known]
                if calls:
                    out.append(f"        calls: {', '.join(calls)}")
        for b in bases:
            if b.split(".")[-1] in known:
                out.append(f"    inherits: {b}")
        return out
    out = [_sig(node) + _doc1(node)]
    calls = [c for c in _calls(node) if c in known]
    if calls:
        out.append(f"    calls: {', '.join(calls)}")
    return out


def kag(target: dict, sources: dict[str, str], gt: set[str], budget: int, stats: dict) -> str:
    """Entities ranked by how directly the target's file and skeleton refer to them:
    (1) names imported by the target's file, (2) other members of modules it imports,
    (3) classes of the target's own file (other than the target), (4) bases of those."""
    by_mod = {module_name(r): r for r in sources}
    trees = {r: _parse(t) for r, t in sources.items()}
    defs: dict[str, list[tuple[str, ast.AST]]] = {}
    for r, tree in trees.items():
        if tree is None:
            continue
        for n in tree.body:
            if isinstance(n, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                defs.setdefault(n.name, []).append((r, n))
    known = set(defs)
    me = target["file"]
    mentioned = set(re.findall(r"[A-Za-z_]\w*", target["skeleton"] + "\n" + sources[me]))
    order: list[tuple[str, ast.AST]] = []
    seen: set[int] = set()

    def add(r, n):
        if id(n) not in seen:
            seen.add(id(n))
            order.append((r, n))

    imps = imports_of(me, trees.get(me), by_mod)
    for r, names in imps:  # (1) imported names
        for nm in names:
            for rr, n in defs.get(nm, []):
                if rr == r:
                    add(rr, n)
    for r, _ in imps:  # (2) members of imported modules, those the file mentions first
        tree = trees.get(r)
        if tree is None:
            continue
        mem = [n for n in tree.body if isinstance(n, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))]
        for n in sorted(mem, key=lambda n: n.name not in mentioned):
            add(r, n)
    tree = trees.get(me)  # (3) the target's own file (target already cut out)
    if tree is not None:
        for n in tree.body:
            if isinstance(n, ast.ClassDef):
                add(me, n)
    for r, n in list(order):  # (4) repository bases of the classes so far
        if isinstance(n, ast.ClassDef):
            for b in n.bases:
                for rr, bn in defs.get(ast.unparse(b).split(".")[-1], []):
                    add(rr, bn)
    # (5) the rest of the repository, most relevant to the skeleton first (BM25), so that
    # KAG fills the same budget as RAG and CAG
    rest = [(r, n) for r, tree in trees.items() if tree is not None for n in tree.body
            if isinstance(n, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
            and id(n) not in seen]  # fmt: skip
    if rest:
        sc = bm25(terms(target["skeleton"]), [terms(f"{n.name} {ast.get_docstring(n) or ''}")
                                              for _, n in rest])  # fmt: skip
        for _, k in sorted(zip(sc, range(len(rest))), key=lambda x: (-x[0], x[1])):
            add(*rest[k])
    pieces, last_mod = [], None
    for r, n in order:
        body = "\n".join(entity_lines(n, known))
        if leaks(ast.unparse(n), gt):
            stats["kag_leak_dropped"] = stats.get("kag_leak_dropped", 0) + 1
            continue
        head = f"# module {module_name(r)} ({r})\n" if r != last_mod else ""
        pieces.append(head + body)
        last_mod = r
    return _fill(pieces, budget)


# ----------------------------------------------------------------------------- oracle, noise


_DEFS: dict = {}


def _def_index(tree) -> dict[str, ast.AST]:
    """name -> first class/function definition (any depth) or module-level assignment."""
    key = id(tree)
    if key not in _DEFS:
        idx: dict[str, ast.AST] = {}
        for n in ast.walk(tree):
            if isinstance(n, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                idx.setdefault(n.name, n)
        for n in tree.body:
            if isinstance(n, (ast.Assign, ast.AnnAssign)):
                for t in n.targets if isinstance(n, ast.Assign) else [n.target]:
                    if isinstance(t, ast.Name):
                        idx.setdefault(t.id, n)
        for n in ast.walk(tree):  # self.x = ... -> "self.x"; class-level fields -> "self.x"
            if isinstance(n, (ast.Assign, ast.AnnAssign)):
                for t in n.targets if isinstance(n, ast.Assign) else [n.target]:
                    if (isinstance(t, ast.Attribute) and isinstance(t.value, ast.Name)
                            and t.value.id == "self"):  # fmt: skip
                        idx.setdefault(f"self.{t.attr}", n)
            if isinstance(n, ast.ClassDef):
                for m in n.body:
                    if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        idx.setdefault(f"self.{m.name}", m)
                    elif isinstance(m, ast.AnnAssign) and isinstance(m.target, ast.Name):
                        idx.setdefault(f"self.{m.target.id}", m)
                    elif isinstance(m, ast.Assign):
                        for t in m.targets:
                            if isinstance(t, ast.Name):
                                idx.setdefault(f"self.{t.id}", m)
        _DEFS[key] = (tree, idx)  # keep the tree alive so its id is not reused
    return _DEFS[key][1]


def oracle(target: dict, sources: dict[str, str], gt: set[str], budget: int, stats: dict) -> str:
    """Full definitions of the target's dependencies (from the ground truth's `deps`); those
    not already visible in the prompt come first. Definitions in the target's own file are
    looked up first, then in the rest of the repository."""
    prompt_names = set(re.findall(r"[A-Za-z_]\w*", target["context"]))
    deps = sorted(target.get("deps") or [], key=lambda d: bare(d) in prompt_names)
    files = [target["file"]] + [r for r in sources if r != target["file"]]
    pieces = []
    for dep in deps:
        for r in files:
            tree = _parse(sources[r])
            hit = _def_index(tree).get(dep) if tree is not None else None
            if hit is None:
                continue
            code = textwrap.dedent(ast.get_source_segment(sources[r], hit, padded=True) or "")
            if code and not leaks(code, gt):
                pieces.append(f"# --- {r} ---\n{code}")
            break
    return _fill(pieces, budget)


def noise(other_sources: dict[str, str], length: int) -> str:
    """Code from another repository, whole lines up to `length` characters."""
    text = "\n".join(f"# --- {r} ---\n{t.rstrip()}" for r, t in other_sources.items())
    return _cut(text, length)


BUILDERS = {"rag": rag, "cag": cag, "kag": kag, "oracle": oracle}


def build_segments(target: dict, sources: dict[str, str], budget: int = BUDGET) -> dict:
    src = without_target(sources, target)
    gt = _sig_lines(target["ground_truth"])
    stats: dict = {}
    seg = {k: f(target, src, gt, budget, stats) for k, f in BUILDERS.items()}
    names = set(re.findall(r"[A-Za-z_]\w*", target["context"] + target["skeleton"]))
    deps = target.get("deps") or []
    cover = {k: [d for d in deps if re.search(rf"(?<!\w){re.escape(bare(d))}(?!\w)", v)]
             for k, v in seg.items()}  # fmt: skip
    return {"target_id": target["target_id"], "repo": target["repo"], "segments": seg,
            "chars": {k: len(v) for k, v in seg.items()}, "deps": deps,
            "deps_in_prompt": [d for d in deps if bare(d) in names], "deps_covered": cover,
            "stats": stats}  # fmt: skip


# ----------------------------------------------------------------------------- assembly


def combo_name(parts) -> str:
    return "+".join(p for p in SEGMENTS + ("oracle", "noise") if p in parts) or "none"


def assemble(segments: dict[str, str], parts, order=SEGMENTS) -> tuple[str, dict]:
    """Context text placed before the target file, and each segment's char span in it."""
    blocks, spans, pos = [], {}, 0
    seq = [p for p in order if p in parts] + [p for p in ("oracle", "noise") if p in parts]
    for p in seq:
        body = segments.get(p, "")
        if not body:
            continue
        block = f"{HEADERS[p]}\n{body.rstrip()}\n\n"
        spans[p] = (pos, pos + len(block))
        blocks.append(block)
        pos += len(block)
    if not blocks:
        return "", {}
    return "".join(blocks) + FILE_HEADER + "\n", spans


# ----------------------------------------------------------------------------- CLI


def build(args) -> None:
    from rg5.exec.apptainer import repo_dirname

    targets = [json.loads(ln) for p in args.targets for ln in p.open() if ln.strip()]
    targets.sort(key=lambda t: t["repo"])
    repos = sorted({t["repo"] for t in targets})
    # noise source: the next repository in sorted order (fixed, never the target's own)
    noise_of = {r: repos[(i + 1) % len(repos)] for i, r in enumerate(repos)}
    noise_cache: dict[str, str] = {}

    def load(repo):
        d = repo_dirname(repo)
        p = args.src / d
        # an empty directory (left by an extraction elsewhere) must not hide the tar
        p = p if p.is_dir() and any(p.iterdir()) else args.src / f"{d}.tar"
        return read_sources(p) if p.exists() else {}

    cache: dict[str, dict] = {}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with args.out.open("w") as f:
        for t in targets:
            d = repo_dirname(t["repo"])
            if d not in cache:
                cache.clear()  # targets are sorted by repo; keep one in memory
                cache[d] = load(t["repo"])
            nr = noise_of[t["repo"]]
            if nr not in noise_cache:
                noise_cache[nr] = noise(load(nr), 4 * args.budget)
            if not cache[d] or t["file"] not in cache[d]:
                f.write(json.dumps({"target_id": t["target_id"], "repo": t["repo"],
                                    "error": "source_missing"}) + "\n")  # fmt: skip
                continue
            rec = build_segments(t, cache[d], args.budget)
            rec["segments"]["noise"] = noise_cache[nr]
            rec["noise_repo"] = nr
            f.write(json.dumps(rec) + "\n")
            n += 1
    print(f"{n}/{len(targets)} targets -> {args.out}")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m rg5.rq3.context")
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--targets", type=Path, nargs="+", required=True)
    b.add_argument("--src", type=Path, required=True, help="checkout tars or directories")
    b.add_argument("--out", type=Path, required=True)
    b.add_argument("--budget", type=int, default=BUDGET)
    a = p.parse_args(argv)
    {"build": build}[a.cmd](a)


if __name__ == "__main__":
    main()
