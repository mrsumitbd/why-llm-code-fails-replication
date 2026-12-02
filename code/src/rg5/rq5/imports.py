"""RQ5 case A: label every import a generation writes.

Each imported top-level module gets one label, checked in this order:

    relative   `from . import x` / `from .m import x` (the repository's own code)
    stdlib     in sys.stdlib_module_names (the running interpreter's list)
    repo       a module or package name anywhere in the repository at its snapshot
               (--repo-modules; generous on purpose, so "invented" stays conservative)
    pypi       a PyPI project, directly (PEP 503 normalised), through common name
               variants (`opensearchpy` -> opensearch-py) or through the pipreqs
               import-name mapping (`yaml` -> PyYAML)
    invented   none of the above (Spracklen et al., USENIX Security 2025)

Two flags qualify the label. `project_symbols`: the import brings in a name that the
prompt's skeleton uses but does not define (`from app.chunks import BaseChunk`), so the
model is guessing where the project's own code lives rather than choosing a library; the
library-selection contrast uses imports without it. `placeholder`: names such as
`your_module` that announce themselves as stand-ins.

The PyPI list is today's (pypi.org/simple, fetched 2026-11-23), so a name squatted after
the models' release counts as real: the invented count is a lower bound.

Each row carries the character offset of the name in the completion, so the replay can
find its first token.

    python -m rg5.rq5.imports --gens $RG5_WORK/rq5/generations \
        --targets study/targets_dev.jsonl --pypi ref/pypi_simple.json \
        --mapping ref/pipreqs_mapping.txt --out $RG5_WORK/rq5/imports_dev.jsonl
"""

from __future__ import annotations

import argparse
import ast
import builtins
import json
import re
import sys
from pathlib import Path

FENCE = re.compile(r"```(?:python|py)?\s*\n(.*?)(?:```|\Z)", re.S)
IMPORT = re.compile(
    r"^[ \t]*(?:from[ \t]+(?P<rel>\.*)(?P<from>[\w.]*)[ \t]+import[ \t]+(?P<names>[^\n#]+)"
    r"|import[ \t]+(?P<mods>[^\n#]+))",
    re.M,
)


def norm(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def code_of(rec: dict) -> tuple[str, int]:
    """The code the model wrote and its offset in the completion: the first fenced block
    for chat models, the whole completion for the base model."""
    text = rec.get("completion") or ""
    if rec.get("prompt_format") == "chat":
        m = FENCE.search(text)
        if m:
            return m.group(1), m.start(1)
    return text, 0


def undefined_names(skeleton: str) -> set[str]:
    """Names the skeleton uses (annotations, bases, decorators) that it does not define."""
    try:
        tree = ast.parse(skeleton.replace("...", "pass"))
    except SyntaxError:
        return set(re.findall(r"\b[A-Z]\w+", skeleton))
    used = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    defined = {n.name for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))}
    return used - defined - set(dir(builtins))


def imports(code: str, base: int = 0):
    """(top-level name, imported names, relative?, char offset of the name) per import."""
    for m in IMPORT.finditer(code):
        if m.group("mods") is not None:
            for part in m.group("mods").split(","):
                mod = part.strip().split(" as ")[0].strip()
                if not re.fullmatch(r"[\w.]+", mod):
                    continue
                top = mod.split(".")[0]
                off = code.find(top, m.start("mods"))
                yield top, [], False, base + off
        else:
            rel = bool(m.group("rel"))
            mod = m.group("from")
            names = [n.strip().split(" as ")[0].strip("() ") for n in m.group("names").split(",")]
            top = mod.split(".")[0] if mod else ""
            off = m.start("from") if mod else m.start("rel")
            yield top, [n for n in names if n], rel, base + off


def variants(top: str) -> set[str]:
    """Distribution names an import name commonly maps to when the pipreqs list misses it:
    x, x-py, py-x, python-x, and x with a trailing "py" split off (opensearchpy ->
    opensearch-py). Errs toward "real", so "invented" stays a lower bound."""
    n = norm(top)
    out = {n, f"{n}-py", f"py-{n}", f"python-{n}"}
    if n.endswith("py") and len(n) > 4:
        out |= {f"{n[:-2]}-py", n[:-2]}
    return out


def label(top, rel, *, stdlib, repo_mods, pypi, mapping) -> str:
    if rel or not top:
        return "relative"
    if top in stdlib:
        return "stdlib"
    if top in repo_mods:
        return "repo"
    if any(v in pypi for v in variants(top)) or norm(mapping.get(top, "")) in pypi:
        return "pypi"
    return "invented"


PLACEHOLDER = re.compile(r"^(your|my|some|example|placeholder)_|^(module|package|mymodule|yourmodule)$")


def main(argv: list[str] | None = None) -> None:
    from rg5.study.evaluate import generations

    p = argparse.ArgumentParser(prog="python -m rg5.rq5.imports")
    p.add_argument("--gens", type=Path, required=True)
    p.add_argument("--targets", type=Path, nargs="+", required=True)
    p.add_argument("--pypi", type=Path, required=True, help="pypi.org/simple JSON (v1)")
    p.add_argument("--mapping", type=Path, required=True, help="pipreqs import:dist mapping")
    p.add_argument("--repo-modules", type=Path, help="JSON {repo: [top-level modules]}")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)

    targets = {}
    for path in a.targets:
        for ln in path.open():
            t = json.loads(ln)
            targets[t["target_id"]] = t
    pypi = {norm(x["name"]) for x in json.loads(a.pypi.read_text())["projects"]}
    mapping = dict(ln.split(":", 1) for ln in a.mapping.read_text().splitlines() if ":" in ln)
    repo_mods = json.loads(a.repo_modules.read_text()) if a.repo_modules else {}
    stdlib = set(sys.stdlib_module_names)

    n_gen = n_imp = 0
    with a.out.open("w") as f:
        for rec in generations(a.gens, set(targets)):
            t = targets[rec["target_id"]]
            code, base = code_of(rec)
            und = undefined_names(t["skeleton"])
            n_gen += 1
            for top, names, rel, off in imports(code, base):
                lab = label(top, rel, stdlib=stdlib, repo_mods=set(repo_mods.get(t["repo"], [])),
                            pypi=pypi, mapping=mapping)  # fmt: skip
                n_imp += 1
                f.write(json.dumps({
                    "gen_key": rec["gen_key"], "target_id": t["target_id"], "repo": t["repo"],
                    "model": rec["model"], "granularity": t["granularity"], "module": top,
                    "names": names, "label": lab, "char_offset": off,
                    "project_symbols": any(n in und for n in names),
                    "placeholder": bool(PLACEHOLDER.search(top)),
                    "repo_checked": t["repo"] in repo_mods,
                }) + "\n")  # fmt: skip
    print(f"{n_gen} generations, {n_imp} imports -> {a.out}")


if __name__ == "__main__":
    main()
