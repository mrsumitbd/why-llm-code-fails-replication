"""RQ3 sensitivity check: headline numbers without the memorised targets.

RQ5 found frozen targets whose original code shares a 50+ token span with The Stack
(study/memorised_targets.csv). This recomputes RQ3's headline numbers without them and
reports, per number, the full-set value, the value without them, and the difference with a
95% bootstrap interval over repositories (each resample draws repositories, then
recomputes both means on the same draw, so the interval is for the paired difference).

Headline numbers:
- same-token (RQ1 failing tokens with a known correct token): gap change vs none, share
  fixed, wrong/right log-prob change, knockout-restores-original;
- free generation: pass-rate change vs none (paired targets), fixes and breaks;
- fix/break attribution: noise flips, knockout undoes, late read-out of the condition's own
  segment (single-segment conditions).

    python -m rg5.rq3.sensitivity --memorised study/memorised_targets.csv --out runs/rq3/sensitivity.json
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
from collections import defaultdict
from pathlib import Path

N_BOOT = 1000
SINGLE = {"rag": "rag", "cag": "cag", "kag": "kag", "oracle": "oracle", "noise3": "noise"}


def paired(vals, n_boot=N_BOOT, seed=0) -> dict:
    """vals: list of (value, repo, memorised). Full mean, mean without memorised, and the
    difference (without - full) with a repository bootstrap interval."""
    import numpy as np

    vals = [v for v in vals if v[0] is not None and v[0] == v[0]]
    if not vals:
        return {"n": 0}
    by = defaultdict(list)
    for x, rp, m in vals:
        by[rp].append((x, m))
    reps = sorted(by)
    arr = {r: (np.array([x for x, _ in by[r]], float), np.array([m for _, m in by[r]], bool)) for r in reps}

    def stat(pick):
        x = np.concatenate([arr[r][0] for r in pick])
        m = np.concatenate([arr[r][1] for r in pick])
        if (~m).sum() == 0:
            return None
        return x.mean(), x[~m].mean()

    full, excl = stat(reps)
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        s = stat([reps[i] for i in rng.choice(len(reps), len(reps))])
        if s:
            diffs.append(s[1] - s[0])
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    n_mem = sum(1 for _, _, m in vals if m)
    return {"n": len(vals), "n_memorised": n_mem, "full": round(float(full), 4),
            "without": round(float(excl), 4), "diff": round(float(excl - full), 4),
            "ci95": [round(float(lo), 4), round(float(hi), 4)]}  # fmt: skip


def same_token(split: str, mem: set, repo_of: dict) -> dict:
    from rg5.rq3.report import metric

    by = defaultdict(dict)
    for f in glob.glob(f"runs/rq3/{split}/sametoken/*.jsonl"):
        model = Path(f).stem.split("_")[0]
        for ln in open(f):
            r = json.loads(ln)
            if r["role"] == "error":
                by[(model, r["case"])][r["cond"]] = r
    acc = defaultdict(lambda: defaultdict(list))
    for (model, _), cs in by.items():
        if "none" not in cs or cs["none"].get("reference_id") is None:
            continue
        r0 = cs["none"]
        for cond, r in cs.items():
            if cond == "none":
                continue
            key = (repo_of.get(r["target_id"], "?"), r["target_id"] in mem)
            for scope in (model, "pooled"):
                a = acc[(scope, cond)]
                a["gap_change"].append((metric(r) - metric(r0), *key))
                a["fixed"].append((float(r["top1"] == r["reference_id"]), *key))
                a["dlp_wrong"].append((r["lp_emitted"] - r0["lp_emitted"], *key))
                if r.get("lp_reference") is not None and r0.get("lp_reference") is not None:
                    a["dlp_right"].append((r["lp_reference"] - r0["lp_reference"], *key))
                ko = r.get("knockout", {}).get("context@all")
                if ko:
                    a["knockout_back"].append((float(ko["emitted_top1"]), *key))
    return {f"{s}|{c}": {k: paired(v) for k, v in a.items()} for (s, c), a in sorted(acc.items())}


def free_gen(split: str, mem: set) -> dict:
    base = {}
    for ln in open(f"runs/study/evals/{split}.jsonl"):
        r = json.loads(ln)
        base[(r["model"], r["target_id"])] = r["outcome"] == "pass"
    acc = defaultdict(lambda: defaultdict(list))
    for f in glob.glob(f"data/rq3/evals/targets_{split}/*.jsonl"):
        for ln in open(f):
            r = json.loads(ln)
            b = base.get((r["model"], r["target_id"]))
            if b is None:
                continue
            p = r["outcome"] == "pass"
            key = (r["repo"], r["target_id"] in mem)
            for scope in (r["model"], "pooled"):
                a = acc[(scope, r["condition"])]
                a["pass_change"].append((float(p) - float(b), *key))
                a["fix"].append((float(p and not b), *key))
                a["break"].append((float(b and not p), *key))
    return {f"{s}|{c}": {k: paired(v) for k, v in a.items()} for (s, c), a in sorted(acc.items())}


def fixattr(split: str, mem: set, repo_of: dict) -> dict:
    from rg5.rq3.fixreport import late_sum

    acc = defaultdict(lambda: defaultdict(list))
    for cf in glob.glob(f"runs/rq3/{split}/fixattr/*/*.jsonl"):
        cond = Path(cf).stem
        mdir = Path(cf).parent
        cases = [json.loads(ln) for ln in open(cf) if ln.strip()]
        rows = defaultdict(dict)
        for rf in (mdir / f"rows_{cond}").glob("*.jsonl"):
            for ln in open(rf):
                r = json.loads(ln)
                rows[r["case"]][r["cond"]] = r
        for n, c in enumerate(cases):
            rs = rows.get(n, {})
            if "none" not in rs or cond not in rs:
                continue
            r = rs[cond]
            key = (repo_of.get(c["target_id"], "?"), c["target_id"] in mem)
            kind = c["error_class"]
            nz = next((k for k in rs if k.startswith("noise") and k != cond), None)
            ko = r.get("knockout", {}).get("context@all")
            for scope in (f"{kind}|all", f"{kind}|{cond}"):
                a = acc[scope]
                if nz:
                    a["noise_flips"].append((float(rs[nz]["top1"] == r["reference_id"]), *key))
                if ko:
                    a["knockout_undoes"].append((float(ko["emitted_top1"]), *key))
            if cond in SINGLE:
                L = len(r["src"])
                acc[f"{kind}|{cond}"]["own_segment_readout"].append(
                    (late_sum(r, SINGLE[cond], range(2 * L // 3, L)), *key))  # fmt: skip
    return {s: {k: paired(v) for k, v in a.items()} for s, a in sorted(acc.items())}


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m rg5.rq3.sensitivity")
    p.add_argument("--memorised", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    mem = {r["target_id"] for r in csv.DictReader(a.memorised.open())}
    out = {"memorised_targets": sorted(mem)}
    for split in ("test", "dev"):
        repo_of = {}
        for ln in open(f"runs/rq3/contexts_{split}.jsonl"):
            r = json.loads(ln)
            repo_of[r["target_id"]] = r["repo"]
        out[split] = {"same_token": same_token(split, mem, repo_of), "free_generation": free_gen(split, mem),
                      "fix_break": fixattr(split, mem, repo_of)}  # fmt: skip
    a.out.write_text(json.dumps(out, indent=1))
    # largest absolute change per family, and any interval that excludes zero
    for split in ("test", "dev"):
        for fam, res in out[split].items():
            cells = [(abs(v["diff"]), s, k, v) for s, d in res.items() for k, v in d.items() if v.get("n_memorised")]
            excl = [c for c in cells if c[3]["ci95"][0] > 0 or c[3]["ci95"][1] < 0]
            top = max(cells, default=None)
            print(split, fam, "cells", len(cells), "CI excludes 0:", len(excl),
                  "max |diff|:", top and (top[1], top[2], top[3]))  # fmt: skip


if __name__ == "__main__":
    main()
