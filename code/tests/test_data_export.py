import json

import numpy as np
import pandas as pd
import pytest

from rg5.data.export import main

REPOS = "full_name,split,license_spdx,rank\no/a,train,MIT,0\no/b,train,NOASSERTION,1\n" \
        "o/c,train,NOASSERTION,2\no/t,test,MIT,3\no/d,dev,MIT,4\n"  # fmt: skip
PILOT = "full_name,license_spdx,role\np/x,MIT,pilot\np/y,,pilot\n"
LICENCE = "repo,decision,licence_found\no/b,keep,Apache-2.0\no/c,drop,\n"


def _setup(tmp_path, extra_target=None):
    (tmp_path / "repos.csv").write_text(REPOS)
    (tmp_path / "pilot.csv").write_text(PILOT)
    (tmp_path / "lic.csv").write_text(LICENCE)
    targets = [{"target_id": f"t{r}", "repo": r, "deps": ["a"]}
               for r in ("o/a", "o/b", "o/c", "p/x", "p/y")]  # fmt: skip
    if extra_target:
        targets.append(extra_target)
    (tmp_path / "targets.jsonl").write_text("".join(json.dumps(t) + "\n" for t in targets))
    (tmp_path / "dev.jsonl").write_text(json.dumps({"target_id": "td", "repo": "o/d"}) + "\n")
    return ["--repos", str(tmp_path / "repos.csv"), "--pilot", str(tmp_path / "pilot.csv"),
            "--licence", str(tmp_path / "lic.csv"), "--targets", str(tmp_path / "targets.jsonl"),
            "--targets", str(tmp_path / "dev.jsonl"), "--out", str(tmp_path / "out")]  # fmt: skip


def _read(tmp_path, name, split):
    return pd.read_parquet(tmp_path / "out" / "data" / name / f"{split}.parquet")


def test_release_layout_licences_and_pilot(tmp_path):
    main(_setup(tmp_path))
    repos = pd.concat([_read(tmp_path, "repositories", s) for s in ("train", "validation", "test")])
    assert sorted(repos["full_name"]) == ["o/a", "o/b", "o/d", "o/t", "p/x"]
    assert repos.set_index("full_name").loc["o/b", "license_spdx"] == "Apache-2.0"
    assert sorted(_read(tmp_path, "targets", "train")["repo"]) == ["o/a", "o/b", "p/x"]
    assert list(_read(tmp_path, "targets", "validation")["repo"]) == ["o/d"]  # dev -> validation
    assert _read(tmp_path, "targets", "train")["deps"].iloc[0] == '["a"]'
    card = (tmp_path / "out" / "README.md").read_text()
    assert "- config_name: targets" in card and "path: data/targets/validation.parquet" in card
    assert "data/targets/test.parquet" not in card  # no test targets given
    man = json.loads((tmp_path / "out" / "manifest.json").read_text())
    assert man["counts"]["targets"] == {"train": 3, "validation": 1}
    assert "data/targets/train.parquet" in man["files"]


def test_unreleased_split_aborts(tmp_path):
    args = _setup(tmp_path, {"target_id": "bad", "repo": "o/t"})
    with pytest.raises(SystemExit, match="unreleased splits"):
        main([*args, "--splits", "train,dev"])
    main(args)  # all splits released: the test-split target is kept
    assert list(_read(tmp_path, "targets", "test")["repo"]) == ["o/t"]


def test_generations_and_states(tmp_path):
    args = _setup(tmp_path)
    gens = [{"gen_key": "g1", "repo": "o/a", "model": "m", "completion": "x",
             "top_logprobs": [[1]]},
            {"gen_key": "g2", "repo": "o/c", "model": "m", "completion": "y"}]  # fmt: skip
    (tmp_path / "gens.jsonl").write_text("".join(json.dumps(g) + "\n" for g in gens))
    (tmp_path / "evals.jsonl").write_text(json.dumps({"gen_key": "g1", "outcome": "pass"}) + "\n")
    rp = tmp_path / "replay"
    rp.mkdir()
    rows = [{"gen_key": "g1"}, {"repo": "o/c", "gen_key": "g2"},  # g1: repo from its generation
            {"repo": "p/x", "gen_key": "g3"}]  # fmt: skip
    (rp / "m.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    np.save(rp / "m_resid.npy", np.arange(3 * 2 * 4, dtype=np.float32).reshape(3, 2, 4))
    main([*args, "--gens", str(tmp_path / "gens.jsonl"), "--evals", str(tmp_path / "evals.jsonl"),
          "--replay", str(rp)])  # fmt: skip
    rp2 = tmp_path / "replay2"
    rp2.mkdir()
    (rp2 / "m.jsonl").write_text(json.dumps({"repo": "o/b", "gen_key": "g4"}) + "\n")
    np.save(rp2 / "m_resid.npy", np.full((1, 2, 4), 7, dtype=np.float32))
    main([*args, "--gens", str(tmp_path / "gens.jsonl"), "--replay", str(rp), "--replay", str(rp2)])
    vec2 = np.load(tmp_path / "out" / "states" / "m.npy")
    assert vec2.shape == (3, 2, 4) and vec2[2, 0, 0] == 7
    main([*args, "--gens", str(tmp_path / "gens.jsonl"), "--evals", str(tmp_path / "evals.jsonl"),
          "--replay", str(rp)])  # back to one replay dir for the checks below
    g = _read(tmp_path, "generations", "train")
    assert list(g["gen_key"]) == ["g1"] and g["outcome"].iloc[0] == "pass"
    assert "top_logprobs" not in g.columns
    vec = np.load(tmp_path / "out" / "states" / "m.npy")
    assert vec.dtype == np.float16 and vec.shape == (2, 2, 4)
    idx = _read(tmp_path, "states", "train")
    assert list(idx["gen_key"]) == ["g1", "g3"] and list(idx["shard_row"]) == [0, 1]
    assert vec[1, 0, 0] == 16.0  # row of p/x, the third replay row


def test_candidates_filter(tmp_path):
    args = _setup(tmp_path)
    cands = tmp_path / "cands"
    cands.mkdir()
    for n in ("o__a", "o__b", "p__x"):
        (cands / f"{n}.jsonl").write_text("{}\n")
    (cands / "o__d.jsonl").write_text("")  # dev repo without candidates
    main([*args, "--candidates", str(cands)])
    repos = pd.concat([_read(tmp_path, "repositories", s) for s in ("train",)])
    assert sorted(repos["full_name"]) == ["o/a", "o/b", "p/x"]
    assert not (tmp_path / "out" / "data" / "repositories" / "validation.parquet").exists()


def test_attr_states_reqs_and_card(tmp_path):
    args = _setup(tmp_path)
    at = tmp_path / "attr"
    at.mkdir()
    rows = [{"repo": "o/a", "gen_key": "g1", "label": 0}, {"repo": "o/c", "gen_key": "g2", "label": 1}]
    (at / "m_attr.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    np.save(at / "m_attr.npy", np.ones((2, 3, 4), dtype=np.float16))
    envs = tmp_path / "envs"
    (envs / "o__a").mkdir(parents=True)
    (envs / "o__a" / "reqs.txt").write_text("pkg==1.0\n")
    main([*args, "--attr", str(at), "--reqs", str(envs)])
    assert np.load(tmp_path / "out" / "attr_states" / "m.npy").shape == (1, 3, 4)
    assert list(_read(tmp_path, "attr_states", "train")["gen_key"]) == ["g1"]
    assert (tmp_path / "out" / "envs" / "o__a.txt").read_text() == "pkg==1.0\n"
    card = (tmp_path / "out" / "README.md").read_text()
    assert "config_name: attr_states" in card and "config_name: envs" not in card
