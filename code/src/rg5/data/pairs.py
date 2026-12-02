"""CodeAutopsy counterfactual pairs: minimal prompt edits that change one fact about one name.

A pair is a sampled target (rg5.data.sample) and an edited copy of it. Each edited copy is a
full target record, so rg5.generate and rg5.evaluate run on it unchanged. Its `target_id`
is the pair id, and `pair_of` points back to the original. Three edits:

- `remove`: the definition (def/class) of a name that the reference code uses is deleted
  from the in-file context. The correct name is then no longer in the prompt.
- `rename`: the name is renamed consistently in the whole repository (token-level, every
  .py file), and in the target's context, skeleton, reference and covering-test ids. The
  model is asked for a name it cannot have memorised. `check` runs the target's covering
  tests on the renamed repository with the renamed reference, and only pairs that pass
  are valid.
- `distractor`: a look-alike copy of the definition (same body, a name at edit distance
  1-2 that the repository does not use) is inserted right after the real one.

Names come from the target's `deps` (rg5.data.targets): module-level names and self.<attr>
accesses of the reference code. A name qualifies when its def/class is in the in-file
context and stays visible in the study's prompt formats (the instruct window and the FIM
prefix + suffix). For a method target, self.<attr> must be a method of the
target's class. Every edit is checked to change only the edited span (`diff_ok`).

    python -m rg5.data.pairs build --targets study/targets_pool.jsonl \
        --src $RG5_WORK/study/src --out study/pairs_pool.jsonl
    sbatch --array=0-$((N-1))%100 --export=ALL,PAIRS=study/pairs_pool.jsonl \
        scripts/narval/pairs_check.sbatch          # one task per repo with rename pairs
    python -m rg5.data.pairs collect --pairs study/pairs_pool.jsonl \
        --out study/pairs_pool_checked.jsonl

Generations for rename pairs must be evaluated on the renamed repository: wrap
rg5.evaluate.evaluate_one in `renamed_repo(container.src, name, new_name)`.
"""

from __future__ import annotations

import argparse
import ast
import builtins
import contextlib
import difflib
import hashlib
import io
import json
import keyword
import random
import tarfile
import tokenize
from collections.abc import Iterator
from pathlib import Path

EDITS = ("remove", "rename", "distractor")
SEED = 20261112

# fresh-name vocabulary for renames: plain words, none of them common Python API names
WORDS = (
    "amber", "basil", "cobalt", "delta", "ember", "fjord", "garnet", "harbor", "indigo",
    "juniper", "kestrel", "lagoon", "marble", "nectar", "onyx", "pebble", "quartz", "raven",
    "saffron", "tundra", "umber", "velvet", "willow", "yarrow", "zephyr", "alder", "birch",
    "cedar", "dune", "elm", "fern", "grove", "heath", "iris", "jade", "kelp", "lotus",
)  # fmt: skip

# attribute names that also live on builtin types: a repo-wide rename would hit those too
_BUILTIN_ATTRS = set().union(
    *(dir(t) for t in (object, dict, list, str, bytes, set, tuple, int, float, type))
) | set(dir(builtins))


# ---------------------------------------------------------------- tokens and names


def name_tokens(src: str) -> list[tokenize.TokenInfo]:
    """NAME tokens of a source text (empty list if it does not tokenize)."""
    try:
        return [t for t in tokenize.generate_tokens(io.StringIO(src).readline)
                if t.type == tokenize.NAME]  # fmt: skip
    except (tokenize.TokenError, IndentationError, SyntaxError):
        return []


def string_tokens(src: str) -> list[str]:
    try:
        return [t.string for t in tokenize.generate_tokens(io.StringIO(src).readline)
                if t.type == tokenize.STRING]  # fmt: skip
    except (tokenize.TokenError, IndentationError, SyntaxError):
        return []


def rename_in_source(src: str, old: str, new: str) -> tuple[str, int]:
    """Replace every NAME token `old` by `new` (identifiers and attribute names; not
    strings or comments). Returns the new text and the number of replacements. Line
    structure is unchanged, so line numbers stay valid."""
    toks = [t for t in name_tokens(src) if t.string == old]
    if not toks:
        return src, 0
    lines = src.splitlines(keepends=True)
    for t in sorted(toks, key=lambda t: (t.start[0], t.start[1]), reverse=True):
        r, c = t.start[0] - 1, t.start[1]
        lines[r] = lines[r][:c] + new + lines[r][c + len(old):]
    return "".join(lines), len(toks)


def rename_test_id(node_id: str, old: str, new: str) -> str:
    """Rename `old` in the class/function parts of a pytest node id (files keep their
    names, so the path is unchanged). Parametrised ids keep their brackets."""
    path, sep, rest = node_id.partition("::")
    if not sep:
        return node_id
    parts = []
    for p in rest.split("::"):
        base, br, tail = p.partition("[")
        parts.append((new if base == old else base) + br + tail)
    return path + sep + "::".join(parts)


def edit_distance(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def _ok_identifier(s: str) -> bool:
    return s.isidentifier() and not keyword.iskeyword(s) and not (
        s.startswith("__") and s.endswith("__"))  # fmt: skip


def lookalike(name: str, taken: set[str]) -> str | None:
    """A name at edit distance 1-2 that the repository does not use: plural/singular,
    a leading underscore added or dropped, an underscore dropped, a trailing underscore."""
    cands = [name + "s"]
    if name.endswith("s") and len(name) > 3:
        cands.append(name[:-1])
    cands.append(name[1:] if name.startswith("_") else "_" + name)
    core = name.strip("_")
    if "_" in core:
        cands.append(name.replace("_", "", 1) if not name.startswith("_")
                     else "_" + core.replace("_", "", 1))  # fmt: skip
    cands.append(name + "_")
    for c in cands:
        if _ok_identifier(c) and c not in taken and 1 <= edit_distance(c, name) <= 2:
            return c
    return None


def fresh_name(name: str, taken: set[str], seed: str) -> str | None:
    """A new identifier in the same style (leading underscores, snake_case or CamelCase)
    that the repository does not use."""
    rng = random.Random(hashlib.sha1(seed.encode()).hexdigest())
    lead = name[: len(name) - len(name.lstrip("_"))]
    camel = name.lstrip("_")[:1].isupper()
    upper = name.lstrip("_").isupper()
    for _ in range(200):
        a, b = rng.sample(WORDS, 2)
        core = (a.capitalize() + b.capitalize()) if camel and not upper else f"{a}_{b}"
        c = lead + (core.upper() if upper else core)
        if _ok_identifier(c) and c not in taken:
            return c
    return None


# ---------------------------------------------------------------- definitions in context


def _span(node) -> tuple[int, int]:
    """0-based [start, end) line span of a def/class including its decorators."""
    start = min([node.lineno] + [d.lineno for d in node.decorator_list])
    return start - 1, node.end_lineno


def find_definition(context: str, target: dict, dep: str) -> tuple[int, int, str] | None:
    """Line span [start, end) of the def/class that `dep` names in the context, and the
    bare name. Module-level names: a top-level def/class. self.<attr> of a method target:
    a method of the target's class."""
    try:
        tree = ast.parse(context)
    except SyntaxError:
        return None
    defs = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
    if dep.startswith("self."):
        attr = dep.split(".", 1)[1]
        if target["kind"] != "method":
            return None
        body = tree.body
        for part in target["qualname"].split(".")[:-1]:
            cls = next((n for n in body if isinstance(n, ast.ClassDef) and n.name == part), None)
            if cls is None:
                return None
            body = cls.body
        node = next((n for n in body if isinstance(n, defs[:2]) and n.name == attr), None)
        return (*_span(node), attr) if node else None
    node = next((n for n in tree.body if isinstance(n, defs) and n.name == dep), None)
    return (*_span(node), dep) if node else None


def visible_texts(target: dict, context_chars: int = 20_000) -> list[str]:
    """The context as the study's prompt formats show it ("none" condition, rg5.prompts):
    the instruct window around the marker and StarCoder2's FIM prefix + suffix. (No study
    model uses the left-to-right base format.)"""
    from rg5.prompts import _window, fim_prompt

    lines = target["context"].splitlines()
    marker = next(i for i, ln in enumerate(lines) if ln.lstrip().startswith("# <<< "))
    return ["\n".join(_window(lines, marker, context_chars)), fim_prompt(target, context_chars)]


def visible_everywhere(target: dict, block: str, context_chars: int = 20_000) -> bool:
    return all(block in t for t in visible_texts(target, context_chars))


# ---------------------------------------------------------------- the three edits


def pair_id(target_id: str, edit: str, name: str) -> str:
    return hashlib.sha1(f"{target_id}|{edit}|{name}".encode()).hexdigest()[:16]


def _parses(text: str) -> bool:
    try:
        ast.parse(text)
        return True
    except SyntaxError:
        return False


def remove_edit(context: str, span: tuple[int, int]) -> str:
    lines = context.splitlines(keepends=True)
    return "".join(lines[: span[0]] + lines[span[1]:])


def distractor_edit(context: str, span: tuple[int, int], name: str, new: str) -> str | None:
    """Insert a copy of the definition, renamed in its def/class line only, after it."""
    lines = context.splitlines(keepends=True)
    block = lines[span[0] : span[1]]
    for k, ln in enumerate(block):
        s = ln.lstrip()
        for kw in ("def ", "async def ", "class "):
            nxt = s[len(kw + name) : len(kw + name) + 1]
            if s.startswith(kw + name) and nxt in ("(", ":", "[", " "):
                copy = block[:k] + [ln.replace(kw + name, kw + new, 1)] + block[k + 1:]
                if not copy[-1].endswith("\n"):
                    copy[-1] += "\n"
                tail = lines[span[1]:]
                return "".join(lines[: span[1]] + ["\n"] + copy + tail)
    return None


def diff_ok(orig: str, edited: str, edit: str, name: str, new: str | None,
            span: tuple[int, int]) -> bool:  # fmt: skip
    """True if the edit changed only what it should."""
    if edit == "rename":
        a, b = name_tokens(orig), name_tokens(edited)
        if len(a) != len(b) or not a:
            return False
        changed = [(x.string, y.string) for x, y in zip(a, b, strict=True) if x.string != y.string]
        rest_a = orig.splitlines()
        rest_b = edited.splitlines()
        return bool(changed) and all(c == (name, new) for c in changed) and \
            len(rest_a) == len(rest_b)  # fmt: skip
    a, b = orig.splitlines(), edited.splitlines()
    ops = [op for op in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes()
           if op[0] != "equal"]  # fmt: skip
    if len(ops) != 1:
        return False
    tag = ops[0][0]
    if edit == "remove":
        return tag == "delete" and b == a[: span[0]] + a[span[1]:]
    if edit == "distractor":
        return tag == "insert" and len(b) - len(a) == (span[1] - span[0]) + 1
    return False


def rename_target(target: dict, name: str, new: str) -> dict:
    out = dict(target)
    for k in ("context", "skeleton", "ground_truth"):
        out[k] = rename_in_source(target[k], name, new)[0]
    out["covering_tests"] = [rename_test_id(t, name, new) for t in target["covering_tests"]]
    out["qualname"] = ".".join(new if p == name else p for p in target["qualname"].split("."))
    return out


# ---------------------------------------------------------------- repository scan


def repo_sources(src_root: Path, repo: str) -> dict[str, str]:
    """Relative path -> text of every .py file of a repo (its checkout tar, or a directory)."""
    name = repo.replace("/", "__")
    tar, tree = src_root / f"{name}.tar", src_root / name
    out = {}
    if tar.exists():
        with tarfile.open(tar) as tf:
            for m in tf.getmembers():
                if m.isfile() and m.name.endswith(".py") and m.name.startswith(name + "/"):
                    f = tf.extractfile(m)
                    if f is not None:
                        out[m.name[len(name) + 1:]] = f.read().decode("utf-8", "replace")
    elif tree.is_dir():
        for p in tree.rglob("*.py"):
            if ".venv" not in p.parts and "site-packages" not in p.parts:
                out[str(p.relative_to(tree))] = p.read_text(errors="replace")
    return out


class RepoIndex:
    """Identifiers and string literals of a repository, for choosing names."""

    def __init__(self, sources: dict[str, str]):
        self.names: set[str] = set()
        self.strings: list[str] = []
        for text in sources.values():
            self.names.update(t.string for t in name_tokens(text))
            self.strings += string_tokens(text)

    def in_strings(self, name: str) -> bool:
        import re

        rx = re.compile(rf"(?<![A-Za-z0-9_]){re.escape(name)}(?![A-Za-z0-9_])")
        return any(rx.search(s) for s in self.strings)


def renamable(name: str, index: RepoIndex) -> bool:
    """Worth a test run: not a builtin attribute or dunder, not used by name in a string
    (getattr, registries, serialisation), at least 3 characters."""
    return (len(name.strip("_")) >= 3 and _ok_identifier(name)
            and name not in _BUILTIN_ATTRS and not index.in_strings(name))  # fmt: skip


# ---------------------------------------------------------------- build


def pairs_for_target(target: dict, index: RepoIndex, per_target: int = 1,
                     context_chars: int = 20_000) -> list[dict]:  # fmt: skip
    """Edited targets for one target: up to `per_target` names, all three edits each where
    possible (the same name for all three, so the edits form a matched triplet)."""
    ctx = target["context"]
    if not _parses(ctx):
        return []
    lines = ctx.splitlines(keepends=True)
    cands = []
    for dep in target.get("deps", []):
        found = find_definition(ctx, target, dep)
        if not found:
            continue
        s, e, name = found
        block = "".join(lines[s:e]).rstrip("\n")
        if block and visible_everywhere(target, block, context_chars):
            cands.append((s, e, name))
    rng = random.Random(f"{SEED}|{target['target_id']}")
    rng.shuffle(cands)
    out = []
    for s, e, name in cands[:per_target]:
        span = (s, e)
        edited = {"remove": remove_edit(ctx, span)}
        new_d = lookalike(name, index.names)
        if new_d:
            d = distractor_edit(ctx, span, name, new_d)
            if d:
                edited["distractor"] = d
        new_r = fresh_name(name, index.names, f"{target['target_id']}|{name}") \
            if renamable(name, index) else None  # fmt: skip
        for edit in EDITS:
            if edit == "rename":
                if not new_r:
                    continue
                rec = rename_target(target, name, new_r)
                new = new_r
            elif edit in edited:
                new = new_d if edit == "distractor" else None
                rec = {**target, "context": edited[edit]}
            else:
                continue
            if not _parses(rec["context"]):
                continue
            pid = pair_id(target["target_id"], edit, name)
            out.append({**rec, "target_id": pid, "pair_of": target["target_id"], "edit": edit,
                        "name": name, "new_name": new, "def_span": [s, e],
                        # which name the correct completion uses, and whether the prompt
                        # still defines it
                        "answer_name": new_r if edit == "rename" else name,
                        "answer_in_prompt": edit != "remove",
                        "diff_ok": diff_ok(ctx, rec["context"], edit, name, new, span),
                        "test_ok": None})  # fmt: skip
    return out


def build(args) -> None:
    by_repo: dict[str, list[dict]] = {}
    for ln in args.targets.open():
        if ln.strip():
            t = json.loads(ln)
            by_repo.setdefault(t["repo"], []).append(t)
    n, stats = 0, {e: 0 for e in EDITS}
    no_pair = 0
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as f:
        for repo, ts in sorted(by_repo.items()):
            index = RepoIndex(repo_sources(args.src, repo))
            for t in ts:
                ps = [p for p in pairs_for_target(t, index, args.per_target, args.context_chars)
                      if p["diff_ok"]]  # fmt: skip
                no_pair += not ps
                for p in ps:
                    stats[p["edit"]] += 1
                    f.write(json.dumps(p) + "\n")
                    n += 1
    print(json.dumps({"targets": sum(map(len, by_repo.values())), "without_pair": no_pair,
                      "pairs": n, "by_edit": stats}))  # fmt: skip


# ---------------------------------------------------------------- check (renames)


@contextlib.contextmanager
def renamed_repo(src: Path, old: str, new: str) -> Iterator[int]:
    """Rename `old` to `new` in every .py file under `src` for the duration of the block,
    then restore the files byte for byte. Yields the number of files changed."""
    saved: dict[Path, bytes] = {}
    try:
        for p in src.rglob("*.py"):
            if ".venv" in p.parts or "site-packages" in p.parts or not p.is_file():
                continue
            raw = p.read_bytes()
            text = raw.decode("utf-8", errors="surrogateescape")
            new_text, k = rename_in_source(text, old, new)
            if k:
                saved[p] = raw
                p.write_bytes(new_text.encode("utf-8", errors="surrogateescape"))
        yield len(saved)
    finally:
        for p, raw in saved.items():
            p.write_bytes(raw)


def load_by_repo(pairs: Path, edit: str | None = "rename") -> dict[str, list[dict]]:
    by_repo: dict[str, list[dict]] = {}
    for ln in pairs.open():
        if ln.strip():
            p = json.loads(ln)
            if edit is None or p["edit"] == edit:
                by_repo.setdefault(p["repo"], []).append(p)
    return dict(sorted(by_repo.items()))


def check(args) -> None:
    from rg5.data.envs import Container
    from rg5.data.oracle import oracle_gen
    from rg5.evaluate import evaluate_one
    from rg5.exec.apptainer import repo_dirname

    repos = load_by_repo(args.pairs)
    names = list(repos)
    todo = [names[args.index]] if args.index is not None else names
    out_dir = args.root / "pairs_check" / args.pairs.stem
    out_dir.mkdir(parents=True, exist_ok=True)
    for repo in todo:
        box = Container.for_repo(args.root, repo, args.apptainer)
        with (out_dir / f"{repo_dirname(repo)}.jsonl").open("w") as f:
            for p in repos[repo]:
                with renamed_repo(box.src, p["name"], p["new_name"]) as n_files:
                    r = evaluate_one(p, oracle_gen(p), args.root, True, args.timeout,
                                     container=box)  # fmt: skip
                f.write(json.dumps({"target_id": p["target_id"], "outcome": r["outcome"],
                                    "exception": r.get("exception"), "files": n_files}) + "\n")
                f.flush()
        print(f"{repo}: {len(repos[repo])} rename pairs", flush=True)


def collect(args) -> None:
    res = {}
    for f in sorted((args.root / "pairs_check" / args.pairs.stem).glob("*.jsonl")):
        for ln in f.open():
            if ln.strip():
                r = json.loads(ln)
                res[r["target_id"]] = r
    kept = {e: 0 for e in EDITS}
    dropped = {"test_fail": 0, "not_run": 0}
    with args.out.open("w") as f:
        for ln in args.pairs.open():
            if not ln.strip():
                continue
            p = json.loads(ln)
            if p["edit"] == "rename":
                r = res.get(p["target_id"])
                if r is None:
                    dropped["not_run"] += 1
                    continue
                p["test_ok"] = r["outcome"] == "pass"
                p["rename_files"] = r["files"]
                if not p["test_ok"]:
                    dropped["test_fail"] += 1
                    continue
            kept[p["edit"]] += 1
            f.write(json.dumps(p) + "\n")
    print(json.dumps({"kept": kept, "dropped_renames": dropped}))


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m rg5.data.pairs")
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--targets", type=Path, required=True)
    b.add_argument("--src", type=Path, required=True, help="dir of <owner__name>.tar checkouts")
    b.add_argument("--out", type=Path, required=True)
    b.add_argument("--per-target", type=int, default=1)
    b.add_argument("--context-chars", type=int, default=20_000)
    for name in ("check", "collect"):
        s = sub.add_parser(name)
        s.add_argument("--root", type=Path, default=None)
        s.add_argument("--pairs", type=Path, required=True)
        if name == "check":
            s.add_argument("--index", type=int)
            s.add_argument("--timeout", type=int, default=600)
            s.add_argument("--apptainer", default="apptainer")
        else:
            s.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)
    if args.cmd != "build":
        from rg5.data.envs import default_root

        args.root = (args.root or default_root()).resolve()
    {"build": build, "check": check, "collect": collect}[args.cmd](args)


if __name__ == "__main__":
    main()
