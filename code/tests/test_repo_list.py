import pandas as pd
import pytest

from rg5.data.repo_list import KEEP_COLUMNS, passing_repos


def tables():
    builds = pd.DataFrame(
        {
            "full_name": ["a/x", "b/y", "c/z", "a/x"],
            "repo_id": [1, 2, 3, 1],
            "snapshot_sha": ["s1", "s2", "s3", "s1"],
            "is_canonical": [True, True, True, False],
            "passes_build": [True, False, True, True],
            "python": ["3.12", "3.13", "3.13", "3.12"],
            "tests": [10, 5, 7, 10],
            "passed": [10, 4, 7, 10],
            "skipped": [0, 0, 0, 0],
            "seconds": [3, 4, 5, 3],
            "run_id": ["build-v2"] * 4,
        }
    )
    snapshots = pd.DataFrame(
        {
            "full_name": ["a/x", "b/y", "c/z"],
            "repo_id": [1, 2, 3],
            "snapshot_sha": ["s1", "s2", "s3"],
            "snapshot_date": pd.to_datetime(["2026-10-01", "2026-10-02", "2026-10-03"], utc=True),
            "n_functions": [20, 30, 40],
            "n_methods": [1, 2, 3],
            "n_classes": [1, 1, 1],
            "py_files": [3, 4, 5],
            "test_file_count": [1, 1, 1],
            "passes_screen": [True, True, True],
            "run_id": ["screen"] * 3,
        }
    )
    repos = pd.DataFrame(
        {
            "full_name": ["a/x", "b/y", "c/z"],
            "repo_id": ["1", "2", "3"],  # stored as strings upstream
            "stars": ["50", "60", "70"],
            "contributors": ["2", "3", "4"],
            "license_spdx": ["MIT", None, None],
            "created_at": ["2026-02-01 00:00:00+00:00"] * 3,
            "run_id": ["discover"] * 3,
        }
    )
    return builds, snapshots, repos


def test_keeps_only_canonical_passing_builds():
    df = passing_repos(*tables())
    assert df["full_name"].tolist() == ["a/x", "c/z"]
    assert list(df.columns) == KEEP_COLUMNS
    assert df["stars"].dtype == "Int64" and df["stars"].tolist() == [50, 70]


def test_rejects_passing_build_without_snapshot():
    b, s, r = tables()
    s = s[s["full_name"] != "c/z"]
    with pytest.raises(ValueError, match="without a snapshot row"):
        passing_repos(b, s, r)
