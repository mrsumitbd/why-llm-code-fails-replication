"""RQ2c (2026-11-12): does the model internally represent that an attribute does not exist?

Three steps:

`label` (CPU): every attribute read `base.attr` in every evaluated generated target gets a
static label from the repository source at its snapshot: exists (1), missing (0) or unknown
(left out). Only cases that can be decided reliably are labelled:

- `self.attr` / `cls.attr` inside a class: names defined in the class body, `self.X = ...`
  anywhere in the class, and the same for base classes defined in the repo (resolved by
  name). Missing only if every base resolves (repo class, `object`, or a builtin class) and
  no class in the chain defines `__getattr__`/`__getattribute__`.
- `mod.attr` where `mod` is an imported repo module: its top-level names and, for a
  package, its submodules. Unknown if the module does `from x import *` or defines
  `__getattr__`.
- `mod.attr` where `mod` is a standard-library module: `hasattr` after importing it.
- `Cls.attr` where `Cls` is a repo class imported or defined in the file: as for `self`.

The span of the attribute name is mapped to the model's completion (same mapping as the
RQ1 cases), so `capture` can read the residual stream at the position that predicts it.

`capture` (GPU): teacher-forced pass over prompt + completion; residual stream at every
layer at the position before the attribute's first token, plus that token's log-probability.

`probe` (CPU): linear probes per layer with repository-grouped folds and nested layer
choice, compared with the token's log-probability alone (the RQ2c confidence baseline) and
with a shuffled-label probe; the AUROC difference probe+logprob vs logprob gets a
repository bootstrap.

    python -m rg5.rq1.attrprobe label --evals pilot/evaluations.jsonl.gz \
        --targets pilot/targets.jsonl.gz --gens pilot/generations --src data/pilot/src \
        --out pilot/rq1/attrprobe
    python -m rg5.rq1.attrprobe capture --model qwen25-coder-7b --labels \
        pilot/rq1/attrprobe/labels.jsonl --gens pilot/generations --out runs/rq1/attrprobe
    python -m rg5.rq1.attrprobe probe --model qwen25-coder-7b --out runs/rq1/attrprobe
"""

from __future__ import annotations

import argparse
import ast
import builtins
import functools
import gzip
import importlib
import importlib.util
import json
import sys
import textwrap
from collections import Counter
from pathlib import Path

DYNAMIC = {"__getattr__", "__getattribute__"}
OBJECT_ATTRS = set(dir(object)) | {"__dict__", "__module__", "__qualname__", "__name__",
                                   "__annotations__", "__wrapped__", "__slots__"}  # fmt: skip


def _rows(path: Path) -> list[dict]:
    op = gzip.open if path.suffix == ".gz" else open
    with op(path, "rt") as f:
        return [json.loads(ln) for ln in f if ln.strip()]


# ----------------------------------------------------------------------------- repo index


class RepoIndex:
    """Classes and modules of one repository at its snapshot (parsed lazily)."""

    def __init__(self, root: Path):
        self.root = root
        self.files = {p.relative_to(root).as_posix(): p for p in root.rglob("*.py")
                      if ".venv" not in p.parts and "site-packages" not in p.parts}  # fmt: skip
        self._trees: dict[str, ast.Module | None] = {}
        self._classes: dict[str, list[tuple[str, ast.ClassDef]]] | None = None

    def tree(self, rel: str, override: str | None = None) -> ast.Module | None:
        if override is not None:
            try:
                return ast.parse(override)
            except SyntaxError:
                return None
        if rel not in self._trees:
            try:
                self._trees[rel] = ast.parse(self.files[rel].read_text(errors="replace"))
            except (SyntaxError, ValueError, KeyError):
                self._trees[rel] = None
        return self._trees[rel]

    def classes(self) -> dict[str, list[tuple[str, ast.ClassDef]]]:
        if self._classes is None:
            self._classes = {}
            for rel in self.files:
                t = self.tree(rel)
                for node in ast.walk(t) if t else []:
                    if isinstance(node, ast.ClassDef):
                        self._classes.setdefault(node.name, []).append((rel, node))
        return self._classes

    def module_file(self, dotted: str) -> tuple[str, bool] | None:
        """(relative path, is_package) of a repo module, trying src/ layouts too."""
        parts = dotted.split(".")
        for prefix in ("", "src/", "lib/"):
            base = prefix + "/".join(parts)
            if f"{base}/__init__.py" in self.files:
                return f"{base}/__init__.py", True
            if f"{base}.py" in self.files:
                return f"{base}.py", False
        return None


def class_names(cls: ast.ClassDef) -> set[str]:
    """Names a class defines: body defs and assignments, and self.X / cls.X assignments."""
    names: set[str] = set()
    for node in cls.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.Assign):
            names |= {t.id for t in node.targets if isinstance(t, ast.Name)}
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names.add(node.target.id)
    for node in ast.walk(cls):
        targets = []
        if isinstance(node, ast.Assign):
            targets = node.targets
        elif isinstance(node, (ast.AnnAssign, ast.AugAssign)):
            targets = [node.target]
        for t in targets:
            for sub in ast.walk(t):
                if (isinstance(sub, ast.Attribute) and isinstance(sub.value, ast.Name)
                        and sub.value.id in ("self", "cls")):  # fmt: skip
                    names.add(sub.attr)
    return names


def _base_name(b: ast.expr) -> str | None:
    """Name of a base class written as a bare name; None for module.Class and the like,
    which usually point outside the repo (a repo class can share the name)."""
    if isinstance(b, ast.Subscript):  # Generic[T], Base[...]
        b = b.value
    return b.id if isinstance(b, ast.Name) else None


def class_lookup(idx: RepoIndex, cls: ast.ClassDef, attr: str, depth: int = 0) -> int | None:
    """1 if attr is defined in cls or its repo bases, 0 if surely not, None if unknown."""
    names = class_names(cls)
    if attr in names or attr in OBJECT_ATTRS:
        return 1
    if names & DYNAMIC or depth > 8:
        return None
    if any(k.arg == "metaclass" for k in cls.keywords):
        return None
    result = 0
    for b in cls.bases:
        name = _base_name(b)
        if name in (None, "object"):
            if name is None:
                return None
            continue
        if isinstance(getattr(builtins, name, None), type):
            if hasattr(getattr(builtins, name), attr):
                return 1
            continue
        defs = idx.classes().get(name, [])
        if len(defs) != 1 or defs[0][1] is cls:
            return None  # external, ambiguous or self-referential base: cannot decide
        r = class_lookup(idx, defs[0][1], attr, depth + 1)
        if r is None or r == 1:
            return r
    return result


def module_names(tree: ast.Module) -> tuple[set[str], bool]:
    """Top-level names of a module, and whether it is open-ended (star import/__getattr__)."""
    names: set[str] = set()
    open_ended = False
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
            open_ended |= node.name == "__getattr__"
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for a in node.names:
                if a.name == "*":
                    open_ended = True
                else:
                    names.add((a.asname or a.name).split(".")[0])
        else:
            for sub in ast.walk(node):  # assignments, also inside if/try at top level
                if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store):
                    names.add(sub.id)
                elif isinstance(sub, (ast.FunctionDef, ast.ClassDef)):
                    names.add(sub.name)
                elif isinstance(sub, (ast.Import, ast.ImportFrom)):
                    names |= {(a.asname or a.name).split(".")[0] for a in sub.names}
    return names, open_ended


def _stdlib(dotted: str) -> bool:
    return dotted.split(".")[0] in sys.stdlib_module_names


IMPORTS = "\0imports"  # binding key for the dotted modules a file imports


def _stdlib_submodule(dotted: str) -> bool:
    """True if `dotted` names a submodule of a standard-library package (urllib.request).
    Such an attribute exists only if something imports the submodule, so the parent
    module's attributes say nothing about it."""
    if not _stdlib(dotted) or "." not in dotted:
        return False
    try:
        return importlib.util.find_spec(dotted) is not None
    except (ImportError, ValueError):
        return False


@functools.cache
def _parent_exposes(parent: str, attr: str) -> bool:
    """Whether a fresh interpreter has `parent.attr` right after `import parent` (os.path:
    yes; urllib.request: no). Checked in a subprocess, because this process may already
    have imported the submodule for another reason."""
    import subprocess

    code = f"import {parent}; print(hasattr({parent}, {attr!r}))"
    p = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True,
                       timeout=60, check=False)  # fmt: skip
    return p.stdout.strip() == "True"


def imported_modules(tree: ast.Module) -> set[str]:
    """Dotted module names a file imports (`import a.b` gives a.b; `from a import b` gives
    a.b too, since b may be a submodule)."""
    out: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            out.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            out.add(node.module)
            out.update(f"{node.module}.{a.name}" for a in node.names if a.name != "*")
    return out


def file_bindings(tree: ast.Module, rel: str) -> dict[str, tuple[str, str]]:
    """Name -> ('module', dotted), ('from', 'mod:name') or ('class', name) for the imports
    and classes of a file. A name bound two different ways (e.g. `import datetime` and
    `from datetime import datetime`, or a function shadowing an import) is left out."""
    pkg = rel.rsplit("/", 1)[0].replace("/", ".") if "/" in rel else ""
    seen: dict[str, set] = {}

    def bind(name: str, b: tuple[str, str]) -> None:
        seen.setdefault(name, set()).add(b)

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.asname:
                    bind(a.asname, ("module", a.name))
                else:
                    bind(a.name.split(".")[0], ("module", a.name.split(".")[0]))
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if node.level:
                base = pkg.split(".")[: len(pkg.split(".")) - (node.level - 1)] if pkg else []
                mod = ".".join([*base, mod] if mod else base)
            for a in node.names:
                if a.name != "*":
                    bind(a.asname or a.name, ("from", f"{mod}:{a.name}"))
        elif isinstance(node, ast.ClassDef):
            bind(node.name, ("class", node.name))
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            bind(node.name, ("other", node.name))
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            bind(node.id, ("other", node.id))  # a variable reusing the name
        elif isinstance(node, ast.arg):
            bind(node.arg, ("other", node.arg))
    return {k: next(iter(v)) for k, v in seen.items() if len(v) == 1}


def label_attr(idx: RepoIndex, binding: dict, enclosing: ast.ClassDef | None,
               node: ast.Attribute) -> tuple[str, int | None]:  # fmt: skip
    """(base kind, label) for one attribute read."""
    base, attr = node.value, node.attr
    if not isinstance(base, ast.Name):
        return "other", None
    if base.id in ("self", "cls") and enclosing is not None:
        return "self", class_lookup(idx, enclosing, attr)
    kind, what = binding.get(base.id, (None, None))
    if kind == "class":
        defs = idx.classes().get(what, [])
        return "class", class_lookup(idx, defs[0][1], attr) if len(defs) == 1 else None
    if kind == "from":  # from pkg import name: a submodule, a class or something else
        mod, name = what.split(":")
        sub = idx.module_file(f"{mod}.{name}" if mod else name)
        if sub is not None:
            kind, what = "module", f"{mod}.{name}" if mod else name
        elif _stdlib_submodule(f"{mod}.{name}"):
            kind, what = "module", f"{mod}.{name}"
        else:
            defs = idx.classes().get(name, [])
            if len(defs) == 1 and idx.module_file(mod) is not None:
                return "class", class_lookup(idx, defs[0][1], attr)
            if _stdlib(mod):
                try:
                    obj = getattr(importlib.import_module(mod), name)
                except Exception:  # noqa: BLE001
                    return "stdlib", None
                return "stdlib", int(hasattr(obj, attr))
            return "other", None
    if kind == "module":
        found = idx.module_file(what)
        if found is not None:
            rel, is_pkg = found
            tree = idx.tree(rel)
            if tree is None:
                return "repo_module", None
            names, open_ended = module_names(tree)
            if attr in names or attr in OBJECT_ATTRS:
                return "repo_module", 1
            if is_pkg and idx.module_file(f"{what}.{attr}") is not None:
                return "repo_module", 1
            return "repo_module", None if open_ended else 0
        if _stdlib(what):
            if _stdlib_submodule(f"{what}.{attr}"):  # e.g. urllib.request, os.path
                sub = f"{what}.{attr}"
                imported = binding.get(IMPORTS, set())
                if _parent_exposes(what, attr) or any(
                        m == sub or m.startswith(sub + ".") for m in imported):  # fmt: skip
                    return "stdlib", 1
                return "stdlib", None  # may be imported elsewhere at run time: undecidable
            try:
                return "stdlib", int(hasattr(importlib.import_module(what), attr))
            except Exception:  # noqa: BLE001
                return "stdlib", None
    return "other", None


def label_target(idx: RepoIndex, target: dict, code: str) -> list[dict]:
    """Labels for every attribute read in the generated target `code` (dedented)."""
    try:
        gen_tree = ast.parse(code)
    except SyntaxError:
        return []
    file_tree = idx.tree(target["file"])
    if file_tree is None:
        return []
    both = ast.Module(body=list(file_tree.body) + list(gen_tree.body), type_ignores=[])
    binding = file_bindings(both, target["file"])
    binding[IMPORTS] = imported_modules(both)
    enclosing: ast.ClassDef | None = None
    owner = target["qualname"].split(".")[0] if "." in target["qualname"] else None
    gen_class = next((n for n in gen_tree.body if isinstance(n, ast.ClassDef)), None)
    if gen_class is not None:
        enclosing = gen_class
    elif owner is not None:  # a method: the class from the file, with this body swapped in
        for n in ast.walk(file_tree):
            if isinstance(n, ast.ClassDef) and n.name == owner:
                name = target["qualname"].split(".")[-1]
                body = [b for b in n.body if getattr(b, "name", None) != name]
                enclosing = ast.ClassDef(name=n.name, bases=n.bases, keywords=n.keywords,
                                         body=body + list(gen_tree.body), decorator_list=[],
                                         type_params=[])  # fmt: skip
                break
    lines = code.splitlines()
    out = []
    for node in ast.walk(gen_tree):
        if not (isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Load)):
            continue
        idx_line, end = node.end_lineno - 1, node.end_col_offset
        start = end - len(node.attr)
        if lines[idx_line][start:end] != node.attr:
            continue  # attribute name not where expected (e.g. line continuation)
        kind, lab = label_attr(idx, binding, enclosing, node)
        out.append({"attr": node.attr, "base_kind": kind, "label": lab,
                    "line_index": idx_line, "col_start": start, "col_end": end})  # fmt: skip
    return out


def label(args) -> None:
    from rg5.rq1.locate import _span_ok, load_gens, map_to_completion

    targets = {t["target_id"]: t for t in _rows(args.targets)}
    gens = load_gens(args.gens)
    excluded = set()
    if args.excluded and args.excluded.exists():
        excluded = {ln.split(",")[0] for ln in args.excluded.read_text().splitlines()[1:]}
    evals = [e for e in _rows(args.evals) if e["target_id"] not in excluded
             and e.get("generated") and e["gen_key"] in gens]  # fmt: skip
    best: dict = {}  # largest-budget run per (model, target), as in the pilot tables
    for e in evals:
        k = (e["model"], e["target_id"])
        b = gens[e["gen_key"]]["decoding"]["max_new_tokens"]
        if k not in best or b > best[k][0]:
            best[k] = (b, e)
    evals = [e for _, e in best.values()]
    indexes: dict[str, RepoIndex] = {}
    stats: Counter = Counter()
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "labels.jsonl").open("w") as fh:
        for ev in evals:
            t, g = targets[ev["target_id"]], gens[ev["gen_key"]]
            root = args.src / t["repo"].replace("/", "__")
            if not root.exists():
                stats["no_repo_src"] += 1
                continue
            idx = indexes.setdefault(t["repo"], RepoIndex(root))
            code = textwrap.dedent(ev["generated"])
            for lab in label_target(idx, t, code):
                stats[f"{lab['base_kind']}:{lab['label']}"] += 1
                if lab["label"] is None:
                    continue
                m = map_to_completion(g, code, lab["line_index"], lab["col_start"], lab["col_end"])
                if m is None or not _span_ok(g, m, lab["attr"]):
                    stats["not_in_completion"] += 1
                    continue
                row = {"model": ev["model"], "gen_key": ev["gen_key"], "target_id": t["target_id"],
                       "repo": t["repo"], "outcome": ev["outcome"],
                       "exception": ev.get("exception"),
                       "error_message": (ev.get("message") or "")[:200], **lab, **m}  # fmt: skip
                fh.write(json.dumps(row) + "\n")
                stats["written"] += 1
    (args.out / "label_stats.json").write_text(json.dumps(dict(sorted(stats.items())), indent=1))
    print(json.dumps(dict(sorted(stats.items())), indent=1))


# ----------------------------------------------------------------------------- capture


def capture(args) -> None:
    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from rg5 import models
    from rg5.rq1.locate import load_gens
    from rg5.rq1.replay import char_to_token, prompt_ids

    spec, rev = models.get(args.model), models.pinned_revision(args.model)
    rows = [r for r in _rows(args.labels) if r["model"] == spec.key]
    gens = load_gens(args.gens)
    by_gen: dict[tuple, list[dict]] = {}
    for r in rows:
        by_gen.setdefault((r["gen_key"], r["part"]), []).append(r)
    keys = sorted(by_gen)[: args.limit]

    tok = AutoTokenizer.from_pretrained(spec.hf_id, revision=rev)
    model = AutoModelForCausalLM.from_pretrained(
        spec.hf_id, revision=rev, torch_dtype=torch.bfloat16, device_map="cuda",
        attn_implementation="sdpa",
    ).eval()  # fmt: skip
    model.requires_grad_(False)
    W_U = model.lm_head.weight

    vecs, meta = [], []
    for n, (gk, part) in enumerate(keys):
        g = gens[gk]
        src = g if part is None else g["parts"][part]
        ids_p = prompt_ids(tok, src["prompt"], src.get("prompt_tokens"))
        gen_ids = src["token_ids"]
        items = []
        for r in by_gen[(gk, part)]:
            t = char_to_token(tok, gen_ids, r["char_start"])
            if t is not None:
                items.append((r, t))
        if not items:
            continue
        pos = [len(ids_p) + t - 1 for _, t in items]  # position whose output predicts token t
        ids = torch.tensor([ids_p + gen_ids[: max(t for _, t in items) + 1]], device="cuda")
        keep: dict[int, torch.Tensor] = {}
        hooks = [
            layer.register_forward_hook(
                lambda _m, _i, o, i=i, keep=keep, pos=pos: keep.__setitem__(
                    i, (o[0] if isinstance(o, tuple) else o)[0, pos]
                )
            )
            for i, layer in enumerate(model.model.layers)
        ]
        with torch.no_grad():
            hidden = model.model(input_ids=ids).last_hidden_state[0, pos]
            logp = torch.log_softmax((hidden @ W_U.T).float(), -1)
        for h in hooks:
            h.remove()
        x = torch.stack([keep[i] for i in range(len(keep))], 1)  # [items, L, d]
        vecs.append(x.to(torch.float16).cpu().numpy())
        for k, (r, t) in enumerate(items):
            tid = gen_ids[t]
            meta.append({key: r[key] for key in ("gen_key", "repo", "target_id", "attr",
                                                 "base_kind", "label", "outcome")}
                        | {"token_index": t, "token": tok.decode([tid]),
                           "logprob": float(logp[k, tid]),
                           "top1": bool(int(logp[k].argmax()) == tid)})  # fmt: skip
        if n % 100 == 0:
            print(f"{n}/{len(keys)}", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    np.save(args.out / f"{spec.key}_attr.npy", np.concatenate(vecs))
    with (args.out / f"{spec.key}_attr.jsonl").open("w") as f:
        for m in meta:
            f.write(json.dumps(m) + "\n")
    print(json.dumps({"model": spec.key, "tokens": len(meta),
                      "missing": sum(m["label"] == 0 for m in meta)}))  # fmt: skip


def realign(args) -> None:
    """Carry captured states over to a new labels.jsonl after a labelling-rule change,
    without a GPU. Capture writes one state per old label row, in (gen_key, part) order and
    label-file order within a generation (rows whose token cannot be found are skipped), so
    the old rows are matched to the captured ones in that order. A row the new labels keep
    takes its new label; a row they drop is dropped; a new row with no captured state is
    listed in <model>_attr_uncaptured.jsonl."""
    import numpy as np

    def key(r):
        return r["gen_key"], r.get("part"), r["line_index"], r["col_start"]

    old = [r for r in _rows(args.old_labels) if r["model"] == args.model]
    new = {key(r): r for r in _rows(args.labels) if r["model"] == args.model}
    by_gen: dict[str, list[dict]] = {}
    for gk, part in sorted({(r["gen_key"], r["part"]) for r in old}):
        by_gen.setdefault(gk, []).extend(r for r in old if (r["gen_key"], r["part"]) == (gk, part))
    meta = [json.loads(ln) for ln in (args.old_dir / f"{args.model}_attr.jsonl").open()]
    X = np.load(args.old_dir / f"{args.model}_attr.npy", mmap_mode="r")
    assert len(meta) == X.shape[0]
    rows_at, i = [], 0  # old label row for each captured state
    while i < len(meta):
        gk = meta[i]["gen_key"]
        cands, j = by_gen[gk], i
        while j < len(meta) and meta[j]["gen_key"] == gk:
            j += 1
        c = 0
        for m in meta[i:j]:  # greedy subsequence match on what capture copied over
            while (cands[c]["attr"], cands[c]["base_kind"], cands[c]["label"]) != (
                    m["attr"], m["base_kind"], m["label"]):  # fmt: skip
                c += 1
            rows_at.append(cands[c])
            c += 1
        i = j
    assert len(rows_at) == len(meta)
    keep, seen = [], set()
    for n, r in enumerate(rows_at):
        nr = new.get(key(r))
        seen.add(key(r))
        if nr is not None:
            keep.append(n)
            meta[n] |= {"base_kind": nr["base_kind"], "label": nr["label"]}
    args.out.mkdir(parents=True, exist_ok=True)
    out = np.lib.format.open_memmap(args.out / f"{args.model}_attr.npy", mode="w+",
                                    dtype=X.dtype, shape=(len(keep), *X.shape[1:]))  # fmt: skip
    for s in range(0, len(keep), 2048):
        out[s : s + 2048] = X[keep[s : s + 2048]]
    out.flush()
    with (args.out / f"{args.model}_attr.jsonl").open("w") as f:
        for n in keep:
            f.write(json.dumps(meta[n]) + "\n")
    unc = [r for k, r in new.items() if k not in seen]
    with (args.out / f"{args.model}_attr_uncaptured.jsonl").open("w") as f:
        for r in unc:
            f.write(json.dumps(r) + "\n")
    changed = sum(1 for n in keep if meta[n]["label"] != rows_at[n]["label"])
    print(json.dumps({"model": args.model, "old": len(meta), "kept": len(keep),
                      "dropped": len(meta) - len(keep), "label_changed": changed,
                      "uncaptured_new_rows": len(unc)}))  # fmt: skip


# ----------------------------------------------------------------------------- probe


def probe(args) -> None:
    import numpy as np

    from rg5.rq1.early import (
        auroc,
        cluster_bootstrap_diff,
        cv_auroc,
        fit_predict,
        group_folds,
    )

    X = np.load(args.out / f"{args.model}_attr.npy", mmap_mode="r")  # [N, L, d]
    meta = [json.loads(ln) for ln in (args.out / f"{args.model}_attr.jsonl").open()]
    # Keep only the first occurrence of each attribute name in a generation: later ones are
    # copies of the model's own earlier decision (pilot: StarCoder2 wrote one missing method
    # 37 times in one class, with high confidence), and would dominate the positives.
    order = sorted(range(len(meta)), key=lambda i: (meta[i]["gen_key"], meta[i]["token_index"]))
    seen, keep = set(), []
    for i in order:
        k = (meta[i]["gen_key"], meta[i]["attr"])
        if k not in seen:
            seen.add(k)
            keep.append(i)
    if not args.first_only:
        keep = list(range(len(meta)))
    drop_t = set(args.exclude_target)
    if args.exclude_targets:
        import csv

        with args.exclude_targets.open() as f:
            drop_t |= {r["target_id"] for r in csv.DictReader(f)}
    keep = sorted(i for i in keep if meta[i]["repo"] not in set(args.exclude_repo)
                  and meta[i]["target_id"] not in drop_t)  # fmt: skip
    X = X[keep]
    meta = [meta[i] for i in keep]
    y = np.array([m["label"] == 0 for m in meta], dtype=float)  # 1 = attribute is missing
    groups = [m["repo"] for m in meta]
    folds = group_folds(groups)
    lp = np.array([[m["logprob"]] for m in meta])
    s_lp = -lp[:, 0]  # the confidence baseline needs no fitting: lower logprob = more suspect
    # what is knowable without the hidden state: kind of base (self, module, class, stdlib),
    # position in the generation, and the logprob itself
    kinds = ("self", "class", "repo_module", "stdlib")
    M = np.array([[m["base_kind"] == k for k in kinds] + [np.log1p(m["token_index"]), m["logprob"]]
                  for m in meta], dtype=float)  # fmt: skip
    s_meta = np.zeros(len(y))
    for tr, te in folds:
        s_meta[te] = fit_predict(M[tr], y[tr], M[te])
    pos_repos = len({g for g, t in zip(groups, y) if t})
    if y.sum() < args.min_positives:
        out = {"model": args.model, "n": len(y), "n_missing": int(y.sum()), "n_repos_with_missing": pos_repos,
               "logprob_auroc": round(auroc(y, s_lp), 4),
               "probe": f"skipped: fewer than {args.min_positives} missing attributes"}  # fmt: skip
        (args.out / f"{args.model}_attr_probe{args.tag}.json").write_text(json.dumps(out, indent=1))
        print(json.dumps(out))
        return
    layers = list(range(0, X.shape[1], args.layer_step))
    per_layer = {}
    for la in layers:
        Xl = np.asarray(X[:, la], dtype=np.float32)
        per_layer[la] = {"auroc": round(cv_auroc(Xl, y, folds), 4),
                         "shuffled": round(cv_auroc(Xl, y, folds, shuffle_seed=0), 4)}  # fmt: skip
    s_probe, s_both, chosen = np.zeros(len(y)), np.zeros(len(y)), []
    for tr, te in folds:
        inner = group_folds([groups[i] for i in tr], seed=1)
        best = max(layers, key=lambda la: cv_auroc(np.asarray(X[tr, la], np.float32), y[tr], inner))
        chosen.append(int(best))
        Xb = np.asarray(X[:, best], dtype=np.float32)
        s_probe[te] = fit_predict(Xb[tr], y[tr], Xb[te])
        both = np.concatenate([Xb, lp], 1)
        s_both[te] = fit_predict(both[tr], y[tr], both[te])
    out = {
        "model": args.model, "n": len(y), "n_missing": int(y.sum()),
        "n_repos": len(set(groups)), "n_repos_with_missing": pos_repos,
        "first_occurrence_only": args.first_only, "logprob_auroc": round(auroc(y, s_lp), 4),
        "layers_chosen": chosen, "probe_auroc_nested": round(auroc(y, s_probe), 4),
        "probe_plus_logprob_auroc_nested": round(auroc(y, s_both), 4),
        "probe_vs_logprob": cluster_bootstrap_diff(y, s_probe, s_lp, groups),
        "probe_plus_logprob_vs_logprob": cluster_bootstrap_diff(y, s_both, s_lp, groups),
        "metadata_auroc": round(auroc(y, s_meta), 4),
        "probe_vs_metadata": cluster_bootstrap_diff(y, s_probe, s_meta, groups),
        "excluded_repos": args.exclude_repo, "excluded_targets": sorted(drop_t),
        "per_layer": per_layer,
    }  # fmt: skip
    (args.out / f"{args.model}_attr_probe{args.tag}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "per_layer"}))


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m rg5.rq1.attrprobe")
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("label")
    a.add_argument("--evals", type=Path, required=True)
    a.add_argument("--targets", type=Path, required=True)
    a.add_argument("--gens", type=Path, required=True)
    a.add_argument("--src", type=Path, required=True, help="dir of repo checkouts")
    a.add_argument("--excluded", type=Path, default=Path("pilot/oracle_excluded.csv"))
    a.add_argument("--out", type=Path, default=Path("runs/rq1/attrprobe"))
    c = sub.add_parser("capture")
    c.add_argument("--model", required=True)
    c.add_argument("--labels", type=Path, required=True)
    c.add_argument("--gens", type=Path, required=True)
    c.add_argument("--out", type=Path, default=Path("runs/rq1/attrprobe"))
    c.add_argument("--limit", type=int)
    r = sub.add_parser("realign", help="carry captured states over to new labels (CPU)")
    r.add_argument("--model", required=True)
    r.add_argument("--old-labels", type=Path, required=True)
    r.add_argument("--labels", type=Path, required=True)
    r.add_argument("--old-dir", type=Path, required=True, help="dir with the captured states")
    r.add_argument("--out", type=Path, required=True)
    q = sub.add_parser("probe")
    q.add_argument("--model", required=True)
    q.add_argument("--out", type=Path, default=Path("runs/rq1/attrprobe"))
    q.add_argument("--layer-step", type=int, default=2)
    q.add_argument("--all-occurrences", dest="first_only", action="store_false")
    q.add_argument("--min-positives", type=int, default=20)
    q.add_argument("--exclude-repo", action="append", default=[], help="robustness check")
    q.add_argument("--exclude-target", action="append", default=[], help="target_id to drop")
    q.add_argument("--exclude-targets", type=Path, help="csv with a target_id column to drop")
    q.add_argument("--tag", default="", help="suffix for the output file")
    args = p.parse_args(argv)
    {"label": label, "capture": capture, "realign": realign, "probe": probe}[args.cmd](args)


if __name__ == "__main__":
    main()
