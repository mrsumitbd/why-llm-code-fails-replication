"""RQ2c follow-up: when an edit along the attribute-exists direction replaces a wrong
(non-existent) attribute name, is the replacement a real member of that object?

rg5.rq2.ablate records the top-5 next tokens before and after each edit. For every
non-existent-attribute read whose object is resolvable statically (self / repo class /
repo module / stdlib, as in rg5.rq1.attrprobe), this collects the object's member names
from the repository snapshot and asks whether a token starts one of them:

- base top-1 (the wrong name's first token): mostly no, by construction;
- base top-2..5 (alternatives the model already considered): the reference rate;
- edited top-1 under each edit, when it differs from the base top-1 and is identifier-like.

If pushing toward "exists" makes the model pick real members more often than its own
alternatives do, the direction carries "which names this object has", not only confidence.

    python -m rg5.rq2.switch --rows $RG5_WORK/rq2/ablate_v2 --labels .../attrprobe/labels.jsonl \
        --evals $RG5_WORK/study/evals/testdev.jsonl --targets targets.jsonl --src <checkouts> \
        --out $RG5_WORK/rq2/ablate_v2/switch_summary.json
"""

from __future__ import annotations

import argparse
import ast
import importlib
import json
import re
import textwrap
from pathlib import Path

IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def token_prefix(text: str) -> str | None:
    """The identifier characters a token contributes to an attribute name, or None.

    '.fetch' -> 'fetch', ' get' -> 'get', '._' -> '_', '(' -> None."""
    t = text.strip()
    t = t.removeprefix(".")
    return t if t and IDENT.match(t) else None


def starts_member(prefix: str | None, members: set[str]) -> bool:
    return bool(prefix) and any(m.startswith(prefix) for m in members)


def class_members(idx, cls: ast.ClassDef, depth: int = 0) -> set[str]:
    """Names defined by a class and its (unambiguous) repo bases."""
    from rg5.rq1.attrprobe import OBJECT_ATTRS, _base_name, class_names

    names = set(class_names(cls)) | OBJECT_ATTRS
    if depth > 8:
        return names
    for b in cls.bases:
        name = _base_name(b)
        defs = idx.classes().get(name, []) if name else []
        if len(defs) == 1 and defs[0][1] is not cls:
            names |= class_members(idx, defs[0][1], depth + 1)
    return names


def members_for(idx, binding: dict, enclosing, node: ast.Attribute) -> set[str] | None:
    """Member names of the object an attribute is read from (None if not resolvable)."""
    from rg5.rq1.attrprobe import _stdlib, module_names

    base = node.value
    if not isinstance(base, ast.Name):
        return None
    if base.id in ("self", "cls") and enclosing is not None:
        return class_members(idx, enclosing)
    kind, what = binding.get(base.id, (None, None))
    if kind == "class":
        defs = idx.classes().get(what, [])
        return class_members(idx, defs[0][1]) if len(defs) == 1 else None
    if kind == "from":
        mod, name = what.split(":")
        if idx.module_file(f"{mod}.{name}" if mod else name) is not None:
            kind, what = "module", f"{mod}.{name}" if mod else name
        else:
            defs = idx.classes().get(name, [])
            if len(defs) == 1:
                return class_members(idx, defs[0][1])
            if _stdlib(mod):
                try:
                    return set(dir(getattr(importlib.import_module(mod), name)))
                except Exception:  # noqa: BLE001
                    return None
            return None
    if kind == "module":
        found = idx.module_file(what)
        if found is not None:
            tree = idx.tree(found[0])
            return module_names(tree)[0] if tree is not None else None
        if _stdlib(what):
            try:
                return set(dir(importlib.import_module(what)))
            except Exception:  # noqa: BLE001
                return None
    return None


def object_members(idx, target: dict, code: str, line_index: int, col_start: int):
    """Members of the object at the attribute read (line_index, col_start) of `code`,
    using the same file context and enclosing-class reconstruction as attrprobe."""
    from rg5.rq1.attrprobe import file_bindings

    try:
        gen_tree = ast.parse(code)
    except SyntaxError:
        return None
    file_tree = idx.tree(target["file"])
    if file_tree is None:
        return None
    both = ast.Module(body=list(file_tree.body) + list(gen_tree.body), type_ignores=[])
    binding = file_bindings(both, target["file"])
    enclosing = next((n for n in gen_tree.body if isinstance(n, ast.ClassDef)), None)
    owner = target["qualname"].split(".")[0] if "." in target["qualname"] else None
    if enclosing is None and owner is not None:
        for n in ast.walk(file_tree):
            if isinstance(n, ast.ClassDef) and n.name == owner:
                name = target["qualname"].split(".")[-1]
                body = [b for b in n.body if getattr(b, "name", None) != name]
                enclosing = ast.ClassDef(name=n.name, bases=n.bases, keywords=n.keywords,
                                         body=body + list(gen_tree.body), decorator_list=[],
                                         type_params=[])  # fmt: skip
                break
    for node in ast.walk(gen_tree):
        if (isinstance(node, ast.Attribute) and node.end_lineno - 1 == line_index
                and node.end_col_offset - len(node.attr) == col_start):  # fmt: skip
            return members_for(idx, binding, enclosing, node)
    return None


def summarise(items: list[dict]) -> dict:
    """items: {base_top5: [[tok, lp]...], edits: {name: top5}, members: set} per read."""
    out = {"n": len(items)}
    base1 = [starts_member(token_prefix(it["base_top5"][0][0]), it["members"]) for it in items]
    alts = [starts_member(token_prefix(t), it["members"])
            for it in items for t, _ in it["base_top5"][1:] if token_prefix(t)]  # fmt: skip
    out["base_top1_is_member_prefix"] = round(sum(base1) / len(items), 4) if items else None
    out["base_alternatives_member_rate"] = round(sum(alts) / len(alts), 4) if alts else None
    out["n_base_alternatives"] = len(alts)
    names = sorted({e for it in items for e in it["edits"]})
    out["edits"] = {}
    for e in names:
        sw = [it for it in items if e in it["edits"]
              and it["edits"][e][0][0] != it["base_top5"][0][0]]  # fmt: skip
        ident = [it for it in sw if token_prefix(it["edits"][e][0][0])]
        hit = [starts_member(token_prefix(it["edits"][e][0][0]), it["members"]) for it in ident]
        out["edits"][e] = {"switched": len(sw), "switched_to_identifier": len(ident),
                           "member_rate": round(sum(hit) / len(hit), 4) if hit else None}  # fmt: skip
    return out


def switch_member(it: dict, edit: str) -> tuple[bool, bool]:
    """(switched to an identifier, and that identifier starts a real member) for one read."""
    top = it["edits"].get(edit)
    if not top or top[0][0] == it["base_top5"][0][0]:
        return False, False
    pre = token_prefix(top[0][0])
    return bool(pre), starts_member(pre, it["members"])


def paired_ci(items: list[dict]) -> dict:
    """Per strength a: share of reads switched to a real member under to_existing@a and
    to_missing@a, their paired difference, and the member rate among identifier switches,
    each with a repository-bootstrap CI; plus the base-alternatives reference rate."""
    from rg5.rq2.report import cluster_ci

    if not items:
        return {}
    g = [it["repo"] for it in items]
    alt_v, alt_g = [], []
    for it in items:
        for t, _ in it["base_top5"][1:]:
            if token_prefix(t):
                alt_v.append(float(starts_member(token_prefix(t), it["members"])))
                alt_g.append(it["repo"])
    out = {"base_alternatives_member_rate": cluster_ci(alt_v, alt_g)}
    alphas = sorted({e.split("@")[1] for it in items for e in it["edits"] if e.startswith("to_existing@")},
                    key=float)  # fmt: skip
    for a in alphas:
        ex = [switch_member(it, f"to_existing@{a}") for it in items]
        mi = [switch_member(it, f"to_missing@{a}") for it in items]
        block = {
            "existing_switch_to_member": cluster_ci([float(m) for _, m in ex], g),
            "missing_switch_to_member": cluster_ci([float(m) for _, m in mi], g),
            "existing_minus_missing": cluster_ci([float(x[1]) - float(y[1]) for x, y in zip(ex, mi, strict=True)], g),
        }  # fmt: skip
        for name, res in (("existing", ex), ("missing", mi)):
            sel = [(float(m), gg) for (s_, m), gg in zip(res, g, strict=True) if s_]
            block[f"{name}_member_given_switch"] = cluster_ci(
                [v for v, _ in sel], [gg for _, gg in sel]
            )
        out[a] = block
    return out


def run(args) -> None:
    from rg5.rq1.attrprobe import RepoIndex
    from rg5.rq2.report import _rows

    targets = {}
    for p in args.targets:
        for ln in p.open():
            if ln.strip():
                t = json.loads(ln)
                targets[t["target_id"]] = t
    rows = {m: [r for r in rs if r["label"] == 0 and "base_top5" in r]
            for m, rs in _rows(args.rows).items()}  # fmt: skip
    need = {r["gen_key"] for rs in rows.values() for r in rs}
    gen_code = {}
    for ln in args.evals.open():
        if ln.strip():
            e = json.loads(ln)
            if e["gen_key"] in need and e.get("generated"):
                gen_code[e["gen_key"]] = textwrap.dedent(e["generated"])
    labs: dict = {}
    for ln in args.labels.open():
        if ln.strip():
            r = json.loads(ln)
            if r["gen_key"] in need and r["label"] == 0:
                labs.setdefault((r["gen_key"], r.get("part"), r["attr"]), []).append(r)
    indexes: dict = {}
    out, unresolved, pooled = {}, {}, []
    for model, rs in rows.items():
        items = []
        for r in rs:
            cand = labs.get((r["gen_key"], r.get("part"), r["attr"]), [])
            t = targets.get(r["target_id"])
            if not cand or t is None or r["gen_key"] not in gen_code:
                unresolved[model] = unresolved.get(model, 0) + 1
                continue
            lab = min(cand, key=lambda x: x["char_start"])
            root = args.src / t["repo"].replace("/", "__")
            if not root.exists():
                unresolved[model] = unresolved.get(model, 0) + 1
                continue
            idx = indexes.setdefault(t["repo"], RepoIndex(root))
            mem = object_members(
                idx, t, gen_code[r["gen_key"]], lab["line_index"], lab["col_start"]
            )
            if not mem:
                unresolved[model] = unresolved.get(model, 0) + 1
                continue
            items.append({"repo": t["repo"], "base_top5": r["base_top5"], "members": mem,
                          "edits": {e: v["top5"] for e, v in r["effects"].items() if v.get("top5")}})  # fmt: skip
        out[model] = summarise(items) | {"unresolved": unresolved.get(model, 0),
                                         "paired": paired_ci(items)}  # fmt: skip
        pooled += items
        print(model, json.dumps(out[model]), flush=True)
    out["pooled"] = {"n": len(pooled), "paired": paired_ci(pooled)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1))


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m rg5.rq2.switch")
    p.add_argument("--rows", type=Path, required=True, help="rg5.rq2.ablate output dir")
    p.add_argument("--labels", type=Path, required=True)
    p.add_argument("--evals", type=Path, required=True)
    p.add_argument("--targets", type=Path, nargs="+", required=True)
    p.add_argument("--src", type=Path, required=True, help="dir of extracted repo checkouts")
    p.add_argument("--out", type=Path, required=True)
    run(p.parse_args(argv))


if __name__ == "__main__":
    main()
