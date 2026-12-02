"""Freeze the RG5 repository list from the shared PyRepo Snapshots 2026 dataset.

This is the only data RG5 shares with RealEval: repositories whose canonical build
installs and whose whole test suite exits 0, each pinned to its snapshot commit.
Everything downstream (targets, contexts, generations) is built in this repo.

    python -m rg5.data.repo_list --out data/frozen

writes `repos.parquet`, `repos.csv` and `manifest.json` (dataset commit, counts).
Reads HF_TOKEN from the environment. Downloads go over plain HTTPS because the
`huggingface_hub` Xet transfer path stalls behind some proxies.
"""

from __future__ import annotations

import argparse
import json
import os
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

DATASET = "mrahman2025/pyrepo-snapshots-2026"
TABLES = ("builds", "snapshots", "repos")

KEEP_COLUMNS = [
    "repo_id",
    "full_name",
    "snapshot_sha",
    "snapshot_date",
    "python",
    "tests",
    "passed",
    "skipped",
    "seconds",
    "n_functions",
    "n_methods",
    "n_classes",
    "py_files",
    "test_file_count",
    "stars",
    "contributors",
    "license_spdx",
    "created_at",
]


def _get(url: str, token: str | None) -> bytes:
    req = urllib.request.Request(url)
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    with urllib.request.urlopen(req, timeout=300) as resp:
        return resp.read()


def resolve_revision(token: str | None, revision: str = "main") -> str:
    info = json.loads(
        _get(f"https://huggingface.co/api/datasets/{DATASET}/revision/{revision}", token)
    )
    return info["sha"]


def fetch_tables(dest: Path, revision: str, token: str | None) -> dict[str, pd.DataFrame]:
    dest.mkdir(parents=True, exist_ok=True)
    out = {}
    for t in TABLES:
        f = dest / f"{t}.parquet"
        if not f.exists():
            url = f"https://huggingface.co/datasets/{DATASET}/resolve/{revision}/data/{t}.parquet"
            f.write_bytes(_get(url, token))
        out[t] = pd.read_parquet(f)
    return out


def passing_repos(
    builds: pd.DataFrame, snapshots: pd.DataFrame, repos: pd.DataFrame
) -> pd.DataFrame:
    """One row per repo whose canonical build passes, joined with snapshot and repo metadata.

    Joins on (full_name, snapshot_sha) because repo_id is missing for a few rows and is
    stored as a string in `repos`.
    """
    b = builds[builds["is_canonical"].astype(bool) & builds["passes_build"].astype(bool)]
    if b["full_name"].duplicated().any():
        dups = b.loc[b["full_name"].duplicated(), "full_name"].tolist()
        raise ValueError(f"more than one canonical passing build for: {dups[:5]}")

    s = snapshots.drop(columns=["repo_id", "run_id"], errors="ignore")
    df = b.merge(s, on=["full_name", "snapshot_sha"], how="left", validate="one_to_one")
    if df["snapshot_date"].isna().any():
        missing = df.loc[df["snapshot_date"].isna(), "full_name"].tolist()
        raise ValueError(f"passing builds without a snapshot row: {missing[:5]}")

    r = repos.drop(columns=["repo_id", "run_id"], errors="ignore").copy()
    for col in ("stars", "contributors"):
        r[col] = pd.to_numeric(r[col], errors="coerce").astype("Int64")
    r["created_at"] = pd.to_datetime(r["created_at"], utc=True, errors="coerce")
    df = df.merge(r, on="full_name", how="left", validate="one_to_one")

    df["repo_id"] = pd.to_numeric(df["repo_id"], errors="coerce").astype("Int64")
    df = df[KEEP_COLUMNS].sort_values("full_name").reset_index(drop=True)
    return df


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m rg5.data.repo_list")
    p.add_argument("--revision", default="main", help="dataset branch, tag or commit")
    p.add_argument("--out", type=Path, default=Path("data/frozen"))
    args = p.parse_args(argv)

    token = os.environ.get("HF_TOKEN")
    sha = resolve_revision(token, args.revision)
    tables = fetch_tables(args.out / "raw" / sha[:12], sha, token)
    df = passing_repos(tables["builds"], tables["snapshots"], tables["repos"])

    args.out.mkdir(parents=True, exist_ok=True)
    df.to_parquet(args.out / "repos.parquet", index=False)
    df[["repo_id", "full_name", "snapshot_sha"]].to_csv(args.out / "repos.csv", index=False)
    canon = tables["builds"]["is_canonical"].astype(bool)
    manifest = {
        "dataset": DATASET,
        "dataset_revision": sha,
        "frozen_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "canonical_builds": int(canon.sum()),
        "screened_repos": int(
            tables["snapshots"]["passes_screen"].fillna(False).astype(bool).sum()
        ),
        "passing_repos": len(df),
        "missing_repo_id": int(df["repo_id"].isna().sum()),
        "unlicensed": int(df["license_spdx"].isna().sum()),
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
