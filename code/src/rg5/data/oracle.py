"""Main-study oracle check: splice each sampled target's ground truth back into its repo and
run its covering tests offline in the repo's Apptainer environment. Targets that fail
(flaky or order-dependent tests, network, environment) are excluded and replaced by
rg5.data.sample --exclude.

One array task per repo (index into the repos of the targets file, sorted):

    python -m rg5.data.oracle run --targets study/targets_test.jsonl --index $SLURM_ARRAY_TASK_ID
    python -m rg5.data.oracle collect --targets study/targets_test.jsonl --out study/oracle_test
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from rg5.data.envs import Container, default_root
from rg5.evaluate import evaluate_one
from rg5.exec.apptainer import repo_dirname


def load(targets: Path) -> dict[str, list[dict]]:
    by_repo: dict[str, list[dict]] = {}
    for ln in targets.open():
        if ln.strip():
            t = json.loads(ln)
            by_repo.setdefault(t["repo"], []).append(t)
    return dict(sorted(by_repo.items()))


def oracle_gen(t: dict) -> dict:
    return {"gen_key": t["target_id"], "model": "oracle",
            "completion": "```python\n" + t["ground_truth"] + "```"}  # fmt: skip


def run(args) -> None:
    repos = load(args.targets)
    names = list(repos)
    todo = [names[args.index]] if args.index is not None else names
    out_dir = args.root / "oracle" / args.targets.stem
    out_dir.mkdir(parents=True, exist_ok=True)
    for repo in todo:
        box = Container.for_repo(args.root, repo, args.apptainer)
        with (out_dir / f"{repo_dirname(repo)}.jsonl").open("w") as f:
            for t in repos[repo]:
                r = evaluate_one(t, oracle_gen(t), args.root, True, args.timeout, container=box)
                r.pop("generated", None)
                f.write(json.dumps(r) + "\n")
                f.flush()
        print(f"{repo}: {len(repos[repo])} targets", flush=True)


def collect(args) -> None:
    rows = []
    for f in sorted((args.root / "oracle" / args.targets.stem).glob("*.jsonl")):
        rows += [json.loads(ln) for ln in f.open() if ln.strip()]
    seen = {r["target_id"] for r in rows}
    missing = [t["target_id"] for ts in load(args.targets).values() for t in ts
               if t["target_id"] not in seen]  # fmt: skip
    failed = [r for r in rows if r["outcome"] != "pass"]
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "excluded.csv").open("w") as f:
        for r in failed:
            f.write(f"{r['target_id']},{r['outcome']},{r.get('exception') or ''}\n")
        for tid in missing:
            f.write(f"{tid},not_run,\n")
    summary = {"targets": len(rows) + len(missing), "pass": len(rows) - len(failed),
               "failed": len(failed), "not_run": len(missing),
               "by_outcome": {o: sum(r["outcome"] == o for r in failed)
                              for o in sorted({r["outcome"] for r in failed})}}  # fmt: skip
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m rg5.data.oracle")
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("run", "collect"):
        s = sub.add_parser(name)
        s.add_argument("--root", type=Path, default=default_root())
        s.add_argument("--targets", type=Path, required=True)
        if name == "run":
            s.add_argument("--index", type=int)
            s.add_argument("--timeout", type=int, default=600)
            s.add_argument("--apptainer", default="apptainer")
        else:
            s.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)
    args.root = args.root.resolve()
    {"run": run, "collect": collect}[args.cmd](args)


if __name__ == "__main__":
    main()
