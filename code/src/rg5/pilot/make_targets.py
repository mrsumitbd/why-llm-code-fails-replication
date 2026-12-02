"""Extract targets from the rebuilt pilot repos and draw the ~500-target pilot sample.

Uses the first 20 repos (pilot, then spares in order) whose rebuild passed the whole
suite. Per repo: up to 8 classes and the rest functions/methods, 25 targets per repo, with
any shortfall filled from repos that have more candidates (at most 40 per repo).

    python -m rg5.pilot.make_targets --pilot data/pilot
writes <pilot>/candidates.jsonl (all) and <pilot>/targets.jsonl (sample).
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import pandas as pd

from rg5.data.targets import extract_repo, to_records
from rg5.exec.apptainer import repo_dirname

SEED, N_REPOS, PER_REPO, MAX_CLASS, MAX_PER_REPO, TOTAL = 20261111, 20, 25, 8, 40, 500


def sample(cands: dict[str, list[dict]], rng: random.Random) -> list[dict]:
    picked: dict[str, list[dict]] = {}
    rest: dict[str, list[dict]] = {}
    for repo, ts in cands.items():
        ts = sorted(ts, key=lambda t: t["target_id"])
        rng.shuffle(ts)
        cls = [t for t in ts if t["granularity"] == "class"][:MAX_CLASS]
        fn = [t for t in ts if t["granularity"] == "function"]
        take = cls + fn[: PER_REPO - len(cls)]
        picked[repo] = take
        rest[repo] = [t for t in fn if t not in take]
    total = sum(map(len, picked.values()))
    while total < TOTAL:
        grew = False
        for repo in sorted(rest, key=lambda r: -len(rest[r])):
            if rest[repo] and len(picked[repo]) < MAX_PER_REPO and total < TOTAL:
                picked[repo].append(rest[repo].pop())
                total += 1
                grew = True
        if not grew:
            break
    return [t for ts in picked.values() for t in ts]


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m rg5.pilot.make_targets")
    p.add_argument("--pilot", type=Path, default=Path("data/pilot"))
    args = p.parse_args(argv)
    repos = pd.read_csv(args.pilot / "repos.csv")
    cands: dict[str, list[dict]] = {}
    for r in repos.itertuples():  # pilot rows first, then spares
        env = args.pilot / "envs" / repo_dirname(r.full_name)
        b = env / "build.json"
        if not b.exists() or json.loads(b.read_text())["outcome"] != "passed":
            continue
        ts = to_records(
            extract_repo(
                args.pilot / "src" / repo_dirname(r.full_name),
                r.full_name,
                r.repo_id,
                r.snapshot_sha,
                env / "coverage.json",
            )
        )
        if ts:
            cands[r.full_name] = ts
        if len(cands) == N_REPOS:
            break
    with (args.pilot / "candidates.jsonl").open("w") as f:
        for ts in cands.values():
            for t in ts:
                f.write(json.dumps(t) + "\n")
    targets = sample(cands, random.Random(SEED))
    with (args.pilot / "targets.jsonl").open("w") as f:
        for t in targets:
            f.write(json.dumps(t) + "\n")
    df = pd.DataFrame(targets)
    print(f"repos: {len(cands)}; candidates: {sum(map(len, cands.values()))}; sampled: {len(df)}")
    print(df.groupby(["repo", "granularity"]).size().unstack(fill_value=0))
    print(df["n_deps"].describe())


if __name__ == "__main__":
    main()
