"""Export the CodeAutopsy release: one Parquet table per record type, internal states as
float16 NumPy shards, and a manifest with counts and checksums.

The release covers the train, dev and test splits of study/repos.csv (Sumit, 2026-11-23:
the split is kept as a recommended one) plus the licensed pilot repositories, which join
the training split, minus the repositories dropped in the licence review
(study/noassertion_review.csv). `--splits` narrows it. Every input row is filtered to the
released repositories, and export fails if an input names a repository of a split that
is not released, so splits cannot mix by accident.

Inputs (each optional except --repos; JSONL files may be gzipped; a directory means
every *.jsonl[.gz] under it):

    --targets   sampled targets (rg5.data.sample)          -> data/targets/<split>.parquet
    --pairs     checked pairs (rg5.data.pairs collect)     -> data/pairs/<split>.parquet
    --gens      generations (rg5.generate output dir)      -> data/generations/<split>.parquet,
    --evals     evaluations (rg5.evaluate output)             joined on gen_key
    --table name=path  any other record type (decisions, controls, labels, ...)
    --replay    rg5.rq1.replay output dir: <model>.jsonl + <model>_resid.npy
                -> states/<model>.npy (float16 [rows, layers, width]) + data/states/
    (--targets, --pairs, --gens, --evals and --replay are repeatable, e.g. pool + dev + test)

The output is a Hugging Face dataset repository as is: data/<record type>/<split>.parquet
with splits train / validation (our dev) / test, and README.md whose front matter declares
one config per record type, so `load_dataset(repo, "targets", split="test")` works.

    python -m rg5.data.export --repos study/repos.csv --pilot pilot/repos.csv \
        --licence study/noassertion_review.csv --targets study/targets_pool.jsonl \
        --pairs study/pairs_pool_checked.jsonl --gens $RG5_WORK/pool/gen \
        --evals $RG5_WORK/pool/eval --table decisions=$RG5_WORK/pool/decisions.jsonl \
        --replay $RG5_WORK/pool/replay --out $RG5_WORK/release/codeautopsy
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path

ALL_SPLITS = ("train", "dev", "test")

# text fields that make the generation table large and are recomputable from targets
_DROP_FROM_GENS = ("token_logprobs", "top_logprobs")


def read_jsonl(path: Path) -> list[dict]:
    files = sorted([*path.rglob("*.jsonl"), *path.rglob("*.jsonl.gz")]) if path.is_dir() \
        else [path]  # fmt: skip
    rows = []
    for f in files:
        op = gzip.open if f.suffix == ".gz" else open
        with op(f, "rt") as fh:
            rows += [json.loads(ln) for ln in fh if ln.strip()]
    return rows


def released_repos(repos_csv: Path, pilot_csv: Path | None, licence_csv: Path | None,
                   splits: tuple[str, ...] = ALL_SPLITS) -> tuple[dict[str, dict], set[str]]:  # fmt: skip
    """(released repo name -> its row, repo names of splits that are not released)."""
    with repos_csv.open() as f:
        rows = list(csv.DictReader(f))
    released = {r["full_name"]: {**r, "source": "study"} for r in rows if r["split"] in splits}
    held_out = {r["full_name"] for r in rows if r["split"] not in splits}
    if pilot_csv:
        with pilot_csv.open() as f:
            for r in csv.DictReader(f):
                if r.get("license_spdx") and "train" in splits:  # pilot joins train
                    released.setdefault(r["full_name"], {**r, "split": "train",
                                                         "source": "pilot"})  # fmt: skip
    if licence_csv:
        with licence_csv.open() as f:
            for r in csv.DictReader(f):
                if r["decision"] == "drop":
                    released.pop(r["repo"], None)
                elif r["repo"] in released and r.get("licence_found"):
                    released[r["repo"]]["license_spdx"] = r["licence_found"]
    return released, held_out


def guard(rows: list[dict], released: dict, held_out: set[str], what: str) -> list[dict]:
    """Keep rows of released repositories; refuse any row of a held-out repository."""
    leak = sorted({r["repo"] for r in rows if r.get("repo") in held_out})
    if leak:
        raise SystemExit(f"{what}: {len(leak)} repositories of unreleased splits, e.g. {leak[:3]}")
    return [r for r in rows if r.get("repo") in released]


def _jsonable(df):
    """Nested lists/dicts as JSON strings so every column has one Arrow type."""
    for c in df.columns:
        if df[c].map(lambda v: isinstance(v, (list, dict))).any():
            df[c] = df[c].map(lambda v: json.dumps(v) if isinstance(v, (list, dict)) else v)
    return df


HF_SPLIT = {"train": "train", "dev": "validation", "test": "test"}


def write_table(rows: list[dict], path: Path) -> int:
    import pandas as pd

    if not rows:
        return 0
    df = _jsonable(pd.DataFrame(rows))
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    return len(df)


def write_split_table(name: str, rows: list[dict], released: dict, out: Path,
                      repo_key: str = "repo") -> dict[str, int]:  # fmt: skip
    """data/<name>/<split>.parquet for each Hugging Face split (train, validation, test);
    a row's split is its repository's split."""
    by: dict[str, list[dict]] = {}
    for r in rows:
        by.setdefault(HF_SPLIT[released[r[repo_key]]["split"]], []).append(r)
    return {sp: write_table(rs, out / "data" / name / f"{sp}.parquet")
            for sp, rs in sorted(by.items())}  # fmt: skip


def dataset_card(counts: dict) -> str:
    """README.md front matter: one config per record type, its splits as data files."""
    lines = ["---", "license: other", "pretty_name: CodeAutopsy", "configs:"]
    for name, per_split in counts.items():
        splits = [sp for sp in ("train", "validation", "test") if per_split.get(sp)]
        if not splits:  # not a table (e.g. the envs files)
            continue
        lines += [f"- config_name: {name}", "  data_files:"]
        for sp in splits:
            lines += [f"  - split: {sp}", f"    path: data/{name}/{sp}.parquet"]
    usage = ("Recommended use of the splits: fit on train, select on validation, report on "
             "test. Internal states are float16 arrays: `states/<model>.npy` at decision and "
             "control tokens (rows indexed by the `states` config) and "
             "`attr_states/<model>.npy` before every labelled attribute read in the "
             "generations (rows indexed by `attr_states`). `envs/<repo>.txt` is the pinned "
             "dependency list of each repository's offline environment. Our annotations are "
             "released under CC BY 4.0; each repository's code keeps its own licence, listed "
             "in the `repositories` config.")  # fmt: skip
    lines += ["---", "", "# CodeAutopsy", "", usage, ""]
    return "\n".join(lines)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def export_states(replays: list[Path], out: Path, released: dict, held_out: set[str],
                  repo_of: dict[str, str] | None = None, rows_suffix: str = "",
                  vec_suffix: str = "_resid", subdir: str = "states"
                  ) -> tuple[list[dict], dict]:  # fmt: skip
    """Per model: the residual vectors of released repositories from every replay dir,
    concatenated into one float16 array (states/<model>.npy), and one index row per
    vector (model, row in the array, replay dir, record)."""
    import numpy as np

    index, counts = [], {}
    stems = {p.stem for d in replays for p in d.glob(f"*{rows_suffix}.jsonl")}
    models = sorted({m.removesuffix(rows_suffix) for m in stems
                     if any((d / f"{m.removesuffix(rows_suffix)}{vec_suffix}.npy").exists()
                            for d in replays)})  # fmt: skip
    (out / subdir).mkdir(parents=True, exist_ok=True)
    for model in models:
        parts, n = [], 0
        for d in replays:
            rows_path = d / f"{model}{rows_suffix}.jsonl"
            vec_path = d / f"{model}{vec_suffix}.npy"
            if not (rows_path.exists() and vec_path.exists()):
                continue
            rows = read_jsonl(rows_path)
            for r in rows:  # replay rows name the generation, not the repository
                if "repo" not in r and repo_of:
                    r["repo"] = repo_of.get(r.get("gen_key"))
            vecs = np.load(vec_path, mmap_mode="r")
            if len(rows) != len(vecs):
                raise SystemExit(f"{d}/{model}: {len(rows)} replay rows but {len(vecs)} vectors")
            guard(rows, released, held_out, f"replay {d}/{model}")
            keep = [i for i, r in enumerate(rows) if r.get("repo") in released]
            parts.append(np.asarray(vecs[keep], dtype=np.float16))
            for i in keep:
                index.append({"model": model, "shard_row": n, "replay": d.name, **rows[i]})
                n += 1
        np.save(out / subdir / f"{model}.npy", np.concatenate(parts))
        counts[model] = n
    return index, counts


def _read_all(paths: list[Path] | None) -> list[dict]:
    return [r for p in paths or [] for r in read_jsonl(p)]


def export(args) -> dict:
    splits = tuple(s.strip() for s in args.splits.split(",") if s.strip())
    released, held_out = released_repos(args.repos, args.pilot, args.licence, splits)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    if args.candidates:  # keep repositories that reach the end of the pipeline
        has = {p.name.removesuffix(".jsonl") for p in args.candidates.glob("*.jsonl")
               if p.stat().st_size > 0}  # fmt: skip
        released = {n: r for n, r in released.items() if n.replace("/", "__") in has}
    repo_of: dict[str, str] = {}
    counts = {"repositories": write_split_table(
        "repositories", [{k: v for k, v in r.items() if k != "rank"} for r in released.values()],
        released, out, repo_key="full_name")}  # fmt: skip
    for name, paths in (("targets", args.targets), ("pairs", args.pairs)):
        if paths:
            counts[name] = write_split_table(
                name, guard(_read_all(paths), released, held_out, name), released, out)
    if args.gens:
        gens = guard([g for g in _read_all(args.gens) if "gen_key" in g],  # not skip logs
                     released, held_out, "generations")
        repo_of = {g["gen_key"]: g["repo"] for g in gens}
        evals = {e["gen_key"]: e for e in _read_all(args.evals)}
        rows = []
        for g in gens:
            g = {k: v for k, v in g.items() if k not in _DROP_FROM_GENS}
            e = evals.get(g["gen_key"], {})
            rows.append({**g, **{k: v for k, v in e.items() if k not in g}})
        counts["generations"] = write_split_table("generations", rows, released, out)
    tables: dict[str, list[Path]] = {}
    for spec in args.table or []:  # NAME=PATH, repeatable; one name may come from many files
        name, _, path = spec.partition("=")
        tables.setdefault(name, []).append(Path(path))
    for name, paths in tables.items():
        counts[name] = write_split_table(
            name, guard(_read_all(paths), released, held_out, name), released, out)
    state_counts = {}
    if args.replay:
        index, state_counts = export_states(args.replay, out, released, held_out, repo_of)
        counts["states"] = write_split_table("states", index, released, out)
    attr_counts = {}
    if args.attr:  # rg5.rq1.attrprobe capture: states before every labelled attribute read
        index, attr_counts = export_states(args.attr, out, released, held_out, repo_of,
                                           rows_suffix="_attr", vec_suffix="_attr",
                                           subdir="attr_states")  # fmt: skip
        counts["attr_states"] = write_split_table("attr_states", index, released, out)
    if args.reqs:  # pinned dependency list of every released repository's environment
        (out / "envs").mkdir(parents=True, exist_ok=True)
        n = 0
        for name in released:
            src = args.reqs / name.replace("/", "__") / "reqs.txt"
            if src.exists():
                (out / "envs" / f"{name.replace('/', '__')}.txt").write_bytes(src.read_bytes())
                n += 1
        counts["envs"] = {"files": n}
    (out / "README.md").write_text(dataset_card(counts))
    files = sorted(p for p in out.rglob("*") if p.is_file() and p.name != "manifest.json")
    manifest = {"name": "CodeAutopsy", "counts": counts, "state_vectors": state_counts,
                "attr_state_vectors": attr_counts,
                "repositories_by_split": {s: sum(r["split"] == s for r in released.values())
                                          for s in splits},
                "pilot_repositories": sum(r["source"] == "pilot" for r in released.values()),
                "files": {str(p.relative_to(out)): {"bytes": p.stat().st_size,
                                                     "sha256": sha256(p)} for p in files}}  # fmt: skip
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(json.dumps({"counts": counts}, indent=1))
    return manifest


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m rg5.data.export")
    p.add_argument("--repos", type=Path, required=True, help="study/repos.csv")
    p.add_argument("--pilot", type=Path, help="pilot/repos.csv")
    p.add_argument("--licence", type=Path, help="study/noassertion_review.csv")
    for opt in ("--targets", "--pairs", "--gens", "--evals"):
        p.add_argument(opt, type=Path, action="append", help="repeatable")
    p.add_argument("--table", action="append", metavar="NAME=PATH")
    p.add_argument("--replay", type=Path, action="append", help="repeatable")
    p.add_argument("--attr", type=Path, action="append",
                   help="rg5.rq1.attrprobe dir: <model>_attr.jsonl + <model>_attr.npy")
    p.add_argument("--reqs", type=Path, help="envs dir: <owner__name>/reqs.txt")
    p.add_argument("--candidates", type=Path,
                   help="dir of <owner__name>.jsonl candidates: release only repositories "
                        "with at least one candidate")  # fmt: skip
    p.add_argument("--splits", default=",".join(ALL_SPLITS),
                   help="splits to release (comma-separated); the pilot joins train")
    p.add_argument("--out", type=Path, required=True)
    export(p.parse_args(argv))


if __name__ == "__main__":
    main()
