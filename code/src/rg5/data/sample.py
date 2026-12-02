"""Draw the main-study test and dev targets: granularity x dependency strata, repo by repo.

Input: study/repos.csv (rg5.data.split; seeded rank, test/dev pools) and the extracted
candidates of the pool repos (rg5.data.targets: one JSONL of target records per repo, or
one combined JSONL with a `repo` field).

Strata: granularity (function = functions and methods, class) x dependencies (few, many).
"Many" means more dependencies than the threshold of that granularity, by default the
median over all candidates of the test and dev pools together, so both strata draw from
comparable halves of the data and test and dev share one definition (pilot: median 2 for
functions, 10 for classes). The thresholds are written to the manifest.

Repos are visited in rank order. Each contributes at most `--per-stratum` function targets
and `--class-per-stratum` class targets to each stratum that is still open (picked at random with a seed per repo), until every stratum
holds its quota. Repos that contribute nothing are not part of the split's sample. Targets
listed in `--exclude` (e.g. oracle failures) are skipped, and rerunning with them excluded
replaces each one by the next candidate in the same order, leaving the rest unchanged.

    python -m rg5.data.sample --repos study/repos.csv --candidates runs/study/candidates \
        --split test --quota 250 --out study
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
from pathlib import Path

import pandas as pd

SEED = 20261112
STRATA = ("function:few", "function:many", "class:few", "class:many")


def load_candidates(path: Path) -> dict[str, list[dict]]:
    files = sorted(path.glob("*.jsonl")) if path.is_dir() else [path]
    out: dict[str, list[dict]] = {}
    for f in files:
        for ln in f.open():
            if ln.strip():
                t = json.loads(ln)
                out.setdefault(t["repo"], []).append(t)
    return out


def pool_order(repos: pd.DataFrame, pilot_csv: Path | None, licence_csv: Path | None
               ) -> list[str]:  # fmt: skip
    """CodeAutopsy release order: train repos by rank, then the licensed pilot repos by
    name, without the repos the licence review dropped."""
    order = list(repos[repos["split"] == "train"].sort_values("rank")["full_name"])
    if pilot_csv and pilot_csv.exists():
        pilot = pd.read_csv(pilot_csv, keep_default_na=False)
        order += sorted(r for r, lic in zip(pilot["full_name"], pilot["license_spdx"],
                                            strict=True) if lic and r not in set(order))  # fmt: skip
    if licence_csv and licence_csv.exists():
        lic = pd.read_csv(licence_csv)
        drop = set(lic.loc[lic["decision"] == "drop", "repo"])
        order = [r for r in order if r not in drop]
    return order


def read_exclude(path: Path) -> set[str]:
    """target_ids from a list (first CSV column) or from a targets JSONL."""
    if not path.exists():
        return set()
    if path.suffix == ".jsonl":
        return {json.loads(ln)["target_id"] for ln in path.open() if ln.strip()}
    return {ln.strip().split(",")[0] for ln in path.read_text().splitlines() if ln.strip()}


def thresholds(cands: dict[str, list[dict]]) -> dict[str, float]:
    out = {}
    for g in ("function", "class"):
        deps = [int(t["n_deps"]) for ts in cands.values() for t in ts if t["granularity"] == g]
        out[g] = float(statistics.median(deps)) if deps else 0.0
    return out


def stratum(t: dict, thr: dict[str, float]) -> str:
    g = t["granularity"]
    return f"{g}:{'many' if int(t['n_deps']) > thr[g] else 'few'}"


def draw(order: list[str], cands: dict[str, list[dict]], thr: dict[str, float], quota: int,
         per_stratum: int | dict[str, int], exclude: set[str],
         seed: int = SEED, include: list[dict] | None = None) -> list[dict]:  # fmt: skip
    """`include`: targets that must be part of the sample (e.g. an earlier sample of the
    same pool). They come first and count toward the quotas and per-repo caps."""
    if isinstance(per_stratum, int):
        per_stratum = {"function": per_stratum, "class": per_stratum}
    filled = {s: 0 for s in STRATA}
    picked, taken = [], {}
    for t in include or []:
        s = stratum(t, thr)
        picked.append({**t, "stratum": s})
        filled[s] += 1
        taken[(t["repo"], s)] = taken.get((t["repo"], s), 0) + 1
    have = {t["target_id"] for t in picked}
    for repo in order:
        if all(filled[s] >= quota for s in STRATA):
            break
        ts = sorted(cands.get(repo, []), key=lambda t: t["target_id"])
        random.Random(f"{seed}|{repo}").shuffle(ts)  # shuffle before excluding: stable order
        ts = [t for t in ts if t["target_id"] not in exclude and t["target_id"] not in have]
        took = {s: taken.get((repo, s), 0) for s in STRATA}
        for t in ts:
            s = stratum(t, thr)
            if filled[s] < quota and took[s] < per_stratum[t["granularity"]]:
                picked.append({**t, "stratum": s})
                filled[s] += 1
                took[s] += 1
    return picked


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m rg5.data.sample")
    p.add_argument("--repos", type=Path, default=Path("study/repos.csv"))
    p.add_argument("--candidates", type=Path, required=True)
    p.add_argument("--split", choices=("test", "dev", "train", "pool"), required=True,
                   help="train: a confirmation sample from the training pool (RQ4), written "
                        "as targets_<--name>.jsonl; pool: the CodeAutopsy release (train "
                        "repos in rank order, then the licensed pilot repos, minus the "
                        "licence-review drops)")  # fmt: skip
    p.add_argument("--pilot", type=Path, default=Path("pilot/repos.csv"),
                   help="pool only: pilot repositories (unlicensed ones are skipped)")
    p.add_argument("--licence", type=Path, default=Path("study/noassertion_review.csv"),
                   help="pool only: licence review; repos marked drop are skipped")  # fmt: skip
    p.add_argument("--name", help="output name (default: the split)")
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--quota", type=int, required=True, help="targets per stratum")
    p.add_argument(
        "--per-stratum", type=int, default=3, help="max function targets per repo and stratum"
    )
    p.add_argument(
        "--class-per-stratum",
        type=int,
        default=5,
        help="max class targets per repo and stratum (decided 2026-11-12: classes "
        "are scarcer per repo, the repo random effect absorbs the clustering)",
    )
    p.add_argument("--exclude", type=Path, action="append",
                   help="target_ids to skip: one per line (CSV: first column) or a targets "
                        "JSONL; repeatable")  # fmt: skip
    p.add_argument("--include", type=Path,
                   help="targets JSONL that the sample must contain (pool: the RQ4 "
                        "confirmation sample, Sumit 2026-11-22)")  # fmt: skip
    p.add_argument("--fn-threshold", type=float, help="override the function median")
    p.add_argument("--class-threshold", type=float, help="override the class median")
    p.add_argument("--out", type=Path, default=Path("study"))
    args = p.parse_args(argv)

    repos = pd.read_csv(args.repos)
    if args.split == "pool":
        order = pool_order(repos, args.pilot, args.licence)
    else:
        order = list(repos[repos["split"] == args.split].sort_values("rank")["full_name"])
    all_cands = load_candidates(args.candidates)
    study = set(repos.loc[repos["split"].isin(["test", "dev"]), "full_name"])
    if study & set(order):
        raise SystemExit("pool order contains test/dev repositories")
    thr = thresholds({r: ts for r, ts in all_cands.items() if r in study})
    cands = {r: ts for r, ts in all_cands.items() if r in set(order)}
    if args.fn_threshold is not None:
        thr["function"] = args.fn_threshold
    if args.class_threshold is not None:
        thr["class"] = args.class_threshold
    exclude = set()
    for path in args.exclude or []:
        exclude |= read_exclude(path)
    caps = {"function": args.per_stratum, "class": args.class_per_stratum}
    include = []
    if args.include:
        include = [json.loads(ln) for ln in args.include.open() if ln.strip()]
        bad = sorted({t["repo"] for t in include} - set(order))
        if bad:
            raise SystemExit(f"--include has targets outside the pool: {bad[:5]}")
    picked = draw(order, cands, thr, args.quota, caps, exclude, seed=args.seed,
                  include=include)  # fmt: skip

    counts = {s: sum(t["stratum"] == s for t in picked) for s in STRATA}
    manifest = {
        "split": args.split, "seed": args.seed, "quota_per_stratum": args.quota,
        "max_per_repo_and_stratum": caps, "dependency_thresholds": thr,
        "thresholds_from": "test+dev pools",
        "pool_repos": len(order), "pool_repos_with_candidates": len(cands),
        "repos_sampled": len({t["repo"] for t in picked}), "targets": len(picked),
        "per_stratum": counts, "excluded": len(exclude), "included": len(include),
        "short": {s: args.quota - n for s, n in counts.items() if n < args.quota},
    }  # fmt: skip
    args.out.mkdir(parents=True, exist_ok=True)
    name = args.name or args.split
    with (args.out / f"targets_{name}.jsonl").open("w") as f:
        for t in picked:
            f.write(json.dumps(t) + "\n")
    (args.out / f"targets_{name}_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
