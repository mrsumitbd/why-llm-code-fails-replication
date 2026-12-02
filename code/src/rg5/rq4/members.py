"""RQ4: real members of the object before `.`, from the repository snapshot (static).

Used by the static baseline (decode only names the object really has) and by the guidance
arm (tell the model the object's members when the probe fires). Resolution reuses the
rules of the RQ2c labeller (rg5.rq1.attrprobe): `self`/`cls` in the enclosing class and its
repository bases, repository modules and packages, repository classes bound in the file,
and standard-library modules. Anything that cannot be decided completely (external bases,
`__getattr__`, star imports, metaclasses) returns None, so the arms never act on a guess.

While a target is being generated its code is incomplete, so the names it defines so far
are read with regular expressions (`self.x = ...`, `def name`), not from the AST.
"""

from __future__ import annotations

import ast
import builtins
import importlib
import re
from pathlib import Path

from rg5.rq1.attrprobe import (
    DYNAMIC,
    OBJECT_ATTRS,
    RepoIndex,
    _base_name,
    _stdlib,
    class_names,
    file_bindings,
    module_names,
)

_SELF_SET = re.compile(r"\b(?:self|cls)\.([A-Za-z_]\w*)\s*(?::[^=\n]*)?=(?!=)")
_DEF = re.compile(r"^\s*(?:async\s+)?def\s+([A-Za-z_]\w*)", re.M)
_CLASS_ATTR = re.compile(r"^    ([A-Za-z_]\w*)\s*(?::[^=\n]*)?=(?!=)", re.M)
_BASE = re.compile(r"([A-Za-z_][\w.]*)\.$")


def class_members(idx: RepoIndex, cls: ast.ClassDef, depth: int = 0) -> set[str] | None:
    """Every name an instance of `cls` has, through its repository bases; None if open."""
    names = class_names(cls) | OBJECT_ATTRS
    if names & DYNAMIC or depth > 8 or any(k.arg == "metaclass" for k in cls.keywords):
        return None
    for b in cls.bases:
        name = _base_name(b)
        if name is None:
            return None
        if name == "object":
            continue
        bt = getattr(builtins, name, None)
        if isinstance(bt, type):
            names |= set(dir(bt))
            continue
        defs = idx.classes().get(name, [])
        if len(defs) != 1 or defs[0][1] is cls:
            return None
        sub = class_members(idx, defs[0][1], depth + 1)
        if sub is None:
            return None
        names |= sub
    return names


class Resolver:
    """Member sets for one target (its repository snapshot and file)."""

    def __init__(self, src_root: Path, target: dict):
        self.t = target
        self.idx = RepoIndex(src_root / target["repo"].replace("/", "__"))
        self.file_tree = self.idx.tree(target["file"])
        self.binding = file_bindings(self.file_tree, target["file"]) if self.file_tree else {}
        self.owner = target["qualname"].split(".")[0] if "." in target["qualname"] else None
        self._cache: dict = {}

    def _enclosing_names(self, code: str) -> set[str] | None:
        """Members of the class the generated code belongs to, with what `code` defines."""
        t = self.t
        extra = set(_SELF_SET.findall(code)) | set(_DEF.findall(code))
        if t["kind"] == "class":
            # the whole class is being generated: attributes set in methods not written yet
            # are unknowable, so `self` cannot be resolved completely
            return None
        if False:  # (kept for reference: header-from-skeleton resolution was incomplete)
            try:
                sk = ast.parse(t["skeleton"].replace("...", "pass"))
                cls = next(n for n in sk.body if isinstance(n, ast.ClassDef))
            except (SyntaxError, StopIteration):
                return None
            extra |= set(_CLASS_ATTR.findall(code))
        elif self.owner is not None and self.file_tree is not None:
            cls = next((n for n in ast.walk(self.file_tree)
                        if isinstance(n, ast.ClassDef) and n.name == self.owner), None)  # fmt: skip
            if cls is None:
                return None
        else:
            return None
        base = class_members(self.idx, cls)
        return None if base is None else base | extra

    def members(self, code: str, base: str) -> set[str] | None:
        """Names available as `<base>.<name>`, given the generated code so far."""
        if base in ("self", "cls"):
            return self._enclosing_names(code)
        if base in self._cache:
            return self._cache[base]
        out = self._resolve(base)
        self._cache[base] = out
        return out

    def _resolve(self, base: str) -> set[str] | None:
        idx = self.idx
        kind, what = self.binding.get(base, (None, None))
        if kind == "class":
            defs = idx.classes().get(what, [])
            return class_members(idx, defs[0][1]) if len(defs) == 1 else None
        if kind == "from":
            mod, name = what.split(":")
            if idx.module_file(f"{mod}.{name}" if mod else name) is not None:
                kind, what = "module", f"{mod}.{name}" if mod else name
            else:
                defs = idx.classes().get(name, [])
                if len(defs) == 1 and idx.module_file(mod) is not None:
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
                rel, is_pkg = found
                tree = idx.tree(rel)
                if tree is None:
                    return None
                names, open_ended = module_names(tree)
                if open_ended:
                    return None
                if is_pkg:
                    pre = rel[: -len("__init__.py")]
                    names |= {f[len(pre):].split("/")[0].removesuffix(".py")
                              for f in idx.files if f.startswith(pre) and f != rel}  # fmt: skip
                return names | OBJECT_ATTRS
            if _stdlib(what):
                try:
                    return set(dir(importlib.import_module(what)))
                except Exception:  # noqa: BLE001
                    return None
        return None


def base_before(text: str) -> str | None:
    """The simple name before a trailing `.` (`self.` -> self, `os.path.` -> None)."""
    m = _BASE.search(text)
    if not m or "." in m.group(1):
        return None
    return m.group(1)
