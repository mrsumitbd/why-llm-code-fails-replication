"""Main-study evaluation: run every generation of the frozen test/dev targets against the
target's covering tests in the repo's offline Apptainer environment (rg5.data.envs).

One array task per repo of the targets file (sorted, same index space as rg5.data.oracle).
Each task reads all generation shards under --gens/<model>/, keeps the ones for its repo,
skips gen_keys already in its output file (ledger, so a resubmit only fills gaps), and runs
them one at a time (an editable install imports from the checkout, so a repo's runs can't
overlap).

    python -m rg5.study.evaluate run --targets study/targets_test.jsonl \
        --gens $RG5_WORK/study/generations --index $SLURM_ARRAY_TASK_ID
    python -m rg5.study.evaluate collect --targets study/targets_test.jsonl \
        --gens $RG5_WORK/study/generations --out $RG5_WORK/study/evals/test.jsonl

`collect` also reports generations that have no evaluation yet (per model), so a missing
array task is visible before any analysis.
"""

from __future__ import annotations

import argparse
import contextlib
import itertools
import json
from collections import Counter
from pathlib import Path

from rg5.data.envs import Container, default_root
from rg5.data.oracle import load
from rg5.exec.apptainer import repo_dirname


def generations(gens, target_ids: set[str]) -> list[dict]:
    """Latest record per gen_key for the given targets (a partial last line is skipped).
    `gens` is one directory of <model>/*.jsonl or a list of them (RQ3: one per condition)."""
    out: dict[str, dict] = {}
    dirs = gens if isinstance(gens, (list, tuple)) else [gens]
    for shard in sorted(p for d in dirs for p in d.glob("*/*.jsonl")):
        with shard.open() as f:
            for ln in f:
                try:
                    g = json.loads(ln)
                except json.JSONDecodeError:
                    continue
                # skipped_too_long.jsonl rows share the directory but carry no gen_key
                if g.get("target_id") in target_ids and "gen_key" in g:
                    out[g["gen_key"]] = g
    return list(out.values())


def out_dir(root: Path, targets: Path, eval_dir: Path | None = None) -> Path:
    """Where per-repo evaluation rows go; RQ3 passes its own --eval-dir so its rows never
    mix with the main study's."""
    return (eval_dir or root / "evals") / targets.stem


def _done(path: Path) -> set[str]:
    if not path.exists():
        return set()
    keys = set()
    for ln in path.open():
        try:
            keys.add(json.loads(ln)["gen_key"])
        except (json.JSONDecodeError, KeyError):
            continue
    return keys


def run(args) -> None:
    from rg5 import models
    from rg5.data.pairs import renamed_repo
    from rg5.evaluate import evaluate_one

    repos = load(args.targets)
    names = list(repos)
    todo = [names[args.index]] if args.index is not None else names
    d = out_dir(args.root, args.targets, args.eval_dir)
    d.mkdir(parents=True, exist_ok=True)
    for repo in todo:
        targets = {t["target_id"]: t for t in repos[repo]}
        path = d / f"{repo_dirname(repo)}.jsonl"
        done = _done(path)
        gens = [g for g in generations(args.gens, set(targets)) if g["gen_key"] not in done]
        if args.models:
            gens = [g for g in gens if g["model"] in args.models]
        gens.sort(key=lambda g: (g["target_id"], g["model"]))
        print(f"{repo}: {len(gens)} generations to evaluate ({len(done)} done)", flush=True)
        if not gens:
            continue
        box = Container.for_repo(args.root, repo, args.apptainer)
        with path.open("a") as f:
            for tid, group in itertools.groupby(gens, key=lambda g: g["target_id"]):
                t = targets[tid]
                # CodeAutopsy rename pairs (rg5.data.pairs) run on the renamed repository
                ctx = renamed_repo(box.src, t["name"], t["new_name"]) \
                    if t.get("edit") == "rename" else contextlib.nullcontext()  # fmt: skip
                with ctx:
                    for g in group:
                        spec = models.get(g["model"])
                        fim = g.get("prompt_format") == "fim"
                        r = evaluate_one(t, g, args.root, spec.instruct, args.timeout, fim,
                                         container=box)  # fmt: skip
                        r["condition"] = g.get("condition", "none")
                        f.write(json.dumps(r) + "\n")
                        f.flush()


def collect(args) -> None:
    repos = load(args.targets)
    tids = {t["target_id"] for ts in repos.values() for t in ts}
    rows: dict[str, dict] = {}
    for f in sorted(out_dir(args.root, args.targets, args.eval_dir).glob("*.jsonl")):
        for ln in f.open():
            try:
                r = json.loads(ln)
            except json.JSONDecodeError:
                continue
            rows[r["gen_key"]] = r
    gens = generations(args.gens, tids)
    missing = Counter(g["model"] for g in gens if g["gen_key"] not in rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as f:
        for r in rows.values():
            f.write(json.dumps(r) + "\n")
    by_model: dict[str, Counter] = {}
    for r in rows.values():
        by_model.setdefault(r["model"], Counter())[r["outcome"]] += 1
    summary = {
        "targets": len(tids),
        "generations": len(gens),
        "evaluated": len(rows),
        "not_evaluated": dict(missing),
        "outcomes": {m: dict(c) for m, c in sorted(by_model.items())},
        "pass_rate": {
            m: round(c["pass"] / sum(c.values()), 4) for m, c in sorted(by_model.items())
        },
    }
    args.out.with_suffix(".summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m rg5.study.evaluate")
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("run", "collect"):
        s = sub.add_parser(name)
        s.add_argument("--root", type=Path, default=default_root())
        s.add_argument("--targets", type=Path, required=True)
        s.add_argument("--gens", type=Path, nargs="+", required=True,
                       help="dir(s) with <model>/*.jsonl")
        s.add_argument("--eval-dir", type=Path, help="default: <root>/evals")
        if name == "run":
            s.add_argument("--index", type=int)
            s.add_argument("--timeout", type=int, default=600)
            s.add_argument("--apptainer", default="apptainer")
            s.add_argument("--models", nargs="*")
        else:
            s.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)
    args.root = args.root.resolve()
    {"run": run, "collect": collect}[args.cmd](args)


if __name__ == "__main__":
    main()
