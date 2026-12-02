"""Class targets for a fill-in-the-middle base model, one method at a time.

A class skeleton has a `...` stub per method, and one FIM middle cannot fill several stubs.
So each method body is its own FIM task, filled in source order: for method i the prefix is
the file before the class, the class header and docstring, the class-level assignments and
methods 0..i-1 with the bodies the model already wrote, then method i's signature and
docstring; the suffix is the remaining methods as signature + `...` stubs (the same view the
instruct models get) and the file after the class. The class is then assembled from the
generated bodies and evaluated like any other class target.
"""

from __future__ import annotations

import ast
import textwrap
from dataclasses import dataclass

from rg5.prompts import FIM_MIDDLE, FIM_PREFIX, FIM_SUFFIX, target_head


@dataclass
class Item:
    kind: str  # "keep" (class-level assignment, kept verbatim) | "method"
    text: str  # verbatim text, or the method's decorators + signature + docstring
    indent: str = ""  # the method's def indentation (methods only)


def _doc_end(node) -> int | None:
    first = node.body[0]
    if (
        isinstance(first, ast.Expr)
        and isinstance(first.value, ast.Constant)
        and isinstance(first.value.value, str)
    ):
        return first.end_lineno
    return None


def class_items(target: dict) -> list[Item]:
    """Class-level assignments and methods of the ground truth, in source order (the same
    members the instruct models' class skeleton shows)."""
    gt = target["ground_truth"]
    lines = gt.splitlines()
    tree = ast.parse(textwrap.dedent(gt))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef))
    items = []
    for node in cls.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            start = min([node.lineno] + [d.lineno for d in node.decorator_list])
            doc = _doc_end(node)
            end = doc if doc else node.body[0].lineno - 1
            end = max(end, node.lineno)  # body on the def line: give the def line
            sig = "\n".join(lines[start - 1 : end]) + "\n"
            def_line = lines[node.lineno - 1]
            items.append(Item("method", sig, def_line[: len(def_line) - len(def_line.lstrip())]))
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            items.append(Item("keep", "\n".join(lines[node.lineno - 1 : node.end_lineno]) + "\n"))
    return items


def methods(target: dict) -> list[int]:
    return [i for i, it in enumerate(class_items(target)) if it.kind == "method"]


def _class_text(target: dict, items: list[Item], bodies: dict[int, str], upto: int) -> str:
    """Header + items[:upto] with generated bodies filled in, + items[upto]'s signature."""
    out = [target_head(target)]
    for i, it in enumerate(items[: upto + 1]):
        out.append("\n" if it.kind == "method" else "")
        out.append(it.text)
        if it.kind == "method" and i < upto:
            out.append(bodies.get(i, ""))
    return "".join(out)


def _stubs(items: list[Item], start: int) -> str:
    out = []
    for it in items[start:]:
        if it.kind == "method":
            out += ["\n", it.text, f"{it.indent}    ...\n"]
        else:
            out.append(it.text)
    return "".join(out)


def method_prompt(target: dict, bodies: dict[int, str], i: int, context_chars: int = 20_000) -> str:
    """FIM prompt for the body of class item i (a method), given earlier generated bodies."""
    items = class_items(target)
    lines = target["context"].splitlines()
    marker = next(k for k, ln in enumerate(lines) if ln.lstrip().startswith("# <<< "))
    keep, used = [], 0
    for ln in reversed(lines[:marker]):
        used += len(ln) + 1
        if used > context_chars * 3 // 4:
            break
        keep.append(ln)
    before = "\n".join(reversed(keep))
    after, used = [], 0
    for ln in lines[marker + 1 :]:
        used += len(ln) + 1
        if used > context_chars // 4:
            break
        after.append(ln)
    prefix = (before + "\n" if before else "") + _class_text(target, items, bodies, i)
    suffix = _stubs(items, i + 1) + "\n" + "\n".join(after) + ("\n" if after else "")
    return f"{FIM_PREFIX}{prefix}{FIM_SUFFIX}{suffix}{FIM_MIDDLE}"


def cut_body(completion: str, def_indent: str) -> str:
    """Keep the lines that belong to the method body (indented deeper than its def)."""
    out = []
    for line in completion.splitlines():
        if line.strip() and not line.startswith((def_indent + " ", def_indent + "\t")):
            break
        out.append(line)
    body = "\n".join(out).strip("\n")
    return body + "\n" if body.strip() else ""


def assemble(target: dict, bodies: dict[int, str]) -> str:
    """The whole class from the header, kept assignments and generated method bodies."""
    items = class_items(target)
    return _class_text(target, items, bodies, len(items) - 1) + (
        bodies.get(len(items) - 1, "") if items and items[-1].kind == "method" else ""
    )
