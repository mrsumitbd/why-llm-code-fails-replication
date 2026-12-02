"""CodeAutopsy static labels on the reference code: model-independent facts about every
attribute read `base.attr` in a target's original implementation.

The rules are those of rg5.rq1.attrprobe (exists 1 / missing 0 / undecidable, left out):
self/cls attributes through the repo class hierarchy, repo modules, standard-library
modules, and repo classes. Here they run on the reference code instead of on a model's
generation, so the labels hold for any model, including ones released later. Each label
also records:

- `site`: `absent` for a missing attribute; otherwise `stdlib`, `same_file` (defined in
  the target's file or in the reference itself), or `other_file` (a repo module, or a
  repo class defined elsewhere, e.g. a base class).
- `in_prompt`: whether the target's in-file context (what the prompt shows) defines the
  name (a def/class of that name, or an assignment to it or to self.<name>).
- `lookalikes`: how many other identifiers in the context are within edit distance 1-2 of
  the name, the material a model could confuse it with.

Columns refer to the dedented reference code (`line_index`, `col_start`, `col_end`).

The reference passes its covering tests, so a "missing" label on it is almost surely a
blind spot of the rules (a stdlib submodule imported elsewhere, a mixin whose attributes
come from the class it is mixed into, isinstance narrowing of `self`). Such reads are not
written as labels. They are counted as `false_missing` in the stats file, which estimates
how often the rules wrongly say "missing", including on generations.

    python -m rg5.data.labels --targets study/targets_pool.jsonl \
        --src $RG5_WORK/study/src --out study/labels_pool.jsonl
"""

from __future__ import annotations

import argparse
import json
import re
import tarfile
import tempfile
import textwrap
from collections import Counter
from pathlib import Path

from rg5.data.pairs import edit_distance, name_tokens
from rg5.rq1.attrprobe import RepoIndex, label_target


def defined_in(context: str, name: str) -> bool:
    pats = (rf"^\s*(async\s+)?def\s+{re.escape(name)}\b", rf"^\s*class\s+{re.escape(name)}\b",
            rf"^\s*(self\.)?{re.escape(name)}\s*(:[^=\n]*)?=[^=]")  # fmt: skip
    return any(re.search(p, context, re.MULTILINE) for p in pats)


def lookalike_count(context_names: set[str], name: str) -> int:
    return sum(1 for n in context_names
               if n != name and abs(len(n) - len(name)) <= 2
               and edit_distance(n, name) <= 2)  # fmt: skip


def site_of(target: dict, lab: dict) -> str:
    """absent (label 0, used for edited copies), stdlib, same_file (defined in the target's file or in the reference
    itself), other_file (a repo module, or a repo class defined elsewhere)."""
    if lab["label"] == 0:
        return "absent"
    if lab["base_kind"] == "stdlib":
        return "stdlib"
    if lab["base_kind"] == "repo_module":
        return "other_file"
    attr = lab["attr"]
    if defined_in(target["context"], attr) or defined_in(textwrap.dedent(target["ground_truth"]), attr):
        return "same_file"
    return "other_file"


def label_reference(idx: RepoIndex, target: dict, stats: Counter | None = None) -> list[dict]:
    code = textwrap.dedent(target["ground_truth"])
    ctx_names = {t.string for t in name_tokens(target["context"])}
    out = []
    for lab in label_target(idx, target, code):
        if lab["label"] is None:
            continue
        if lab["label"] == 0:  # the reference works: a blind spot, not a missing name
            if stats is not None:
                stats["false_missing"] += 1
                stats[f"false_missing:{lab['base_kind']}"] += 1
            continue
        out.append({"target_id": target["target_id"], "repo": target["repo"], **lab,
                    "site": site_of(target, lab),
                    "in_prompt": defined_in(target["context"], lab["attr"]),
                    "lookalikes": lookalike_count(ctx_names, lab["attr"])})  # fmt: skip
    return out


def repo_root(src: Path, repo: str, tmp: Path) -> Path | None:
    """The repo's checkout: its tar's .py files extracted to `tmp`, else a directory under
    `src`. The tar comes first: on Narval src/<name>/ is an empty bind-mount point."""
    name = repo.replace("/", "__")
    tar = src / f"{name}.tar"
    if not tar.exists():
        return src / name if (src / name).is_dir() else None
    with tarfile.open(tar) as tf:
        members = [m for m in tf.getmembers() if m.isfile() and m.name.endswith(".py")
                   and m.name.startswith(name + "/")]  # fmt: skip
        tf.extractall(tmp, members=members, filter="data")
    return tmp / name


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m rg5.data.labels")
    p.add_argument("--targets", type=Path, required=True)
    p.add_argument("--src", type=Path, required=True, help="dir of checkouts or <name>.tar")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)
    by_repo: dict[str, list[dict]] = {}
    for ln in args.targets.open():
        if ln.strip():
            t = json.loads(ln)
            by_repo.setdefault(t["repo"], []).append(t)
    stats: Counter = Counter()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as fh:
        for repo, ts in sorted(by_repo.items()):
            with tempfile.TemporaryDirectory() as tmp:
                root = repo_root(args.src, repo, Path(tmp))
                if root is None:
                    stats["no_repo_src"] += len(ts)
                    continue
                idx = RepoIndex(root)
                for t in ts:
                    for row in label_reference(idx, t, stats):
                        stats[f"{row['base_kind']}:{row['label']}"] += 1
                        stats[f"site:{row['site']}"] += 1
                        fh.write(json.dumps(row) + "\n")
    stats["decidable"] = sum(v for k, v in stats.items() if k.endswith(":1")) + \
        stats["false_missing"]  # fmt: skip
    summary = dict(sorted(stats.items()))
    args.out.with_suffix(".stats.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
