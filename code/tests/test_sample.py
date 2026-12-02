from rg5.data.sample import STRATA, draw, stratum, thresholds


def _cands(n_repos=10, per=20):
    out = {}
    for r in range(n_repos):
        out[f"o/r{r}"] = [
            {"target_id": f"{r}-{i}", "repo": f"o/r{r}", "n_deps": i % 7,
             "granularity": "class" if i % 4 == 0 else "function"}
            for i in range(per)
        ]  # fmt: skip
    return out


def test_quota_caps_and_rank_order():
    c = _cands()
    thr = thresholds(c)
    order = sorted(c)
    got = draw(order, c, thr, quota=5, per_stratum=2, exclude=set())
    for s in STRATA:
        assert sum(t["stratum"] == s for t in got) <= 5
    per = {}
    for t in got:
        per[(t["repo"], t["stratum"])] = per.get((t["repo"], t["stratum"]), 0) + 1
    assert max(per.values()) <= 2
    used = [r for r in order if any(t["repo"] == r for t in got)]
    assert used == order[: len(used)]  # repos used strictly in rank order


def test_exclusion_replaces_only_the_excluded():
    c = _cands()
    thr = thresholds(c)
    a = draw(sorted(c), c, thr, 5, 2, set())
    drop = a[0]["target_id"]
    b = draw(sorted(c), c, thr, 5, 2, {drop})
    assert drop not in {t["target_id"] for t in b}
    assert len({t["target_id"] for t in a} - {t["target_id"] for t in b}) == 1
    assert stratum({"granularity": "class", "n_deps": 10}, {"class": 10}) == "class:few"


def test_class_cap_separate_from_function_cap():
    c = _cands(n_repos=3, per=60)
    got = draw(sorted(c), c, thresholds(c), 100, {"function": 1, "class": 4}, set())
    per = {}
    for t in got:
        per[(t["repo"], t["stratum"])] = per.get((t["repo"], t["stratum"]), 0) + 1
    assert max(v for (_, s), v in per.items() if s.startswith("function")) == 1
    assert max(v for (_, s), v in per.items() if s.startswith("class")) == 4


def test_pool_order_and_exclude(tmp_path):
    import pandas as pd

    from rg5.data.sample import pool_order, read_exclude

    repos = pd.DataFrame({"full_name": ["o/b", "o/a", "o/t", "o/c"],
                          "split": ["train", "train", "test", "train"], "rank": [1, 0, 2, 3]})  # fmt: skip
    (tmp_path / "pilot.csv").write_text("full_name,license_spdx\np/z,MIT\np/y,\no/a,MIT\n")
    (tmp_path / "lic.csv").write_text("repo,decision,licence_found\no/c,drop,\no/b,keep,MIT\n")
    assert pool_order(repos, tmp_path / "pilot.csv", tmp_path / "lic.csv") == ["o/a", "o/b", "p/z"]
    (tmp_path / "x.jsonl").write_text('{"target_id": "t1"}\n{"target_id": "t2"}\n')
    (tmp_path / "x.csv").write_text("t3,fail\nt4,pass\n")
    assert read_exclude(tmp_path / "x.jsonl") | read_exclude(tmp_path / "x.csv") == \
        {"t1", "t2", "t3", "t4"}  # fmt: skip


def test_include_counts_toward_quota_and_caps():
    c = _cands()
    thr = thresholds(c)
    first = draw(sorted(c)[3:], c, thr, quota=2, per_stratum=1, exclude=set())
    got = draw(sorted(c), c, thr, quota=5, per_stratum=2, exclude=set(), include=first)
    ids = [t["target_id"] for t in got]
    assert {t["target_id"] for t in first} <= set(ids) and len(ids) == len(set(ids))
    for s in STRATA:
        assert sum(t["stratum"] == s for t in got) <= 5
    per = {}
    for t in got:
        per[(t["repo"], t["stratum"])] = per.get((t["repo"], t["stratum"]), 0) + 1
    assert max(per.values()) <= 2
