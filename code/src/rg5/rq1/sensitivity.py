"""RQ1 sensitivity to memorised targets: rerun the headline numbers without a set of
targets (e.g. RQ5's memorisation scan: original code with a >=50-token verbatim span in
The Stack) and report full, excluded and their difference with repo-cluster bootstrap CIs.

The bootstrap is paired: each replicate resamples repos with replacement, then computes
every headline statistic on the resample with and without the excluded targets, so the
difference CI accounts for the two estimates sharing almost all their data.

    # point estimates (and all mechanism effects) on the full and the reduced data
    python -m rg5.rq1.sensitivity point --tokens T.csv --outcomes O.csv --exclude M.json --out D
    # bootstrap shard (one Slurm array task)
    python -m rg5.rq1.sensitivity boot ... --task 3 --reps 10 --out D
    # combine shards into D/sensitivity.{json,md}
    python -m rg5.rq1.sensitivity combine --out D

Inputs: tokens.csv from ``rg5.study.mechanism --attn`` and outcomes.csv from
``rg5.study.rq1``.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

HEAD_OUTCOMES = ("runtime:raised_in_generated", "runtime:deeper_via_generated",
                 "runtime:outside_generated")  # fmt: skip
HEAD_MEASURES = ("mlp_late", "attn_emitted_max", "attn_prompt_mean")
CATS = ("pass", "wrong_behaviour", "runtime:raised_in_generated",
        "runtime:deeper_via_generated", "runtime:outside_generated", "syntax:genuine")  # fmt: skip


def load_exclude(path: Path, split: str | None = None) -> set[str]:
    """Target ids from a CSV (target_id column) or JSON (list of ids, list of records with
    target_id, or a dict holding such a list). With ``split``, keep records of that split."""

    def ok(r):
        return split is None or "split" not in r or r["split"] == split

    if path.suffix == ".csv":
        with open(path) as f:
            return {r["target_id"] for r in csv.DictReader(f) if ok(r)}
    obj = json.loads(path.read_text())
    if isinstance(obj, dict):
        lists = [v for v in obj.values() if isinstance(v, list)]
        if not lists:
            return set(obj)  # {target_id: info}
        obj = max(lists, key=len)
    return {r if isinstance(r, str) else r["target_id"] for r in obj
            if isinstance(r, str) or ok(r)}  # fmt: skip


def paired(tok):
    keep = tok.groupby("case").role.nunique()
    return tok[tok.case.isin(keep[keep == 2].index)]


def headline(tok, oc, full_effects: bool = False) -> dict[str, float]:
    """Flat dict of headline statistics. ``tok`` is mechanism's tokens.csv, ``oc`` the
    outcomes table (one row per model x target)."""
    import numpy as np

    from rg5.study.mechanism import correct_vs_emitted, error_effects

    h: dict[str, float] = {}
    h["n_targets"] = len(oc[["repo", "target_id"]].drop_duplicates())  # with multiplicity
    h["n_repos"] = oc.repo.nunique()
    for m, g in oc.groupby("model"):
        h[f"pass_rate|{m}"] = float((g.outcome == "pass").mean())
    for c in CATS:
        h[f"rate|{c}"] = float((oc.outcome == c).mean())
    t = paired(tok)
    h["n_failing_tokens"] = int((t.error == 1).sum())
    h["n_failing_cases"] = int(t[t.error == 1].case.nunique())
    kw = {} if full_effects else {"measures": HEAD_MEASURES, "outcomes": HEAD_OUTCOMES}
    for adj in (False, True):
        for r in error_effects(t, adjust_confidence=adj, **kw):
            if "effect" in r:
                k = f"{'adj' if adj else 'raw'}|{r['outcome']}|{r['measure']}|{r['names']}"
                h[k] = r["effect"]
                if full_effects:
                    h[k + "|p"] = r["p"]
    if "attn_correct_max" in t:
        cv = correct_vs_emitted(t)
        h["wrongname|n"] = cv.get("n", 0)
        g = cv.get("error_correct_vs_control_own_max", {})
        for k in ("error_mean", "control_mean", "effect"):
            h[f"wrongname|{k}"] = g.get(k, np.nan)
        h["wrongname|correct_minus_emitted"] = cv.get("correct_minus_emitted_max", {}).get(
            "mean_diff", np.nan
        )
    return {k: float(v) for k, v in h.items()}


def compare(tok, oc, excl: set[str], full_effects: bool = False) -> dict[str, dict]:
    a = headline(tok, oc, full_effects)
    b = headline(tok[~tok.target_id.isin(excl)], oc[~oc.target_id.isin(excl)], full_effects)
    return {"full": a, "excluded": b}


def resample(tok, oc, rng):
    """Repo-cluster bootstrap draw; repos and cases relabelled so duplicates stay distinct."""
    import pandas as pd

    repos = oc.repo.unique()
    draw = rng.choice(repos, size=len(repos), replace=True)
    tg, og = dict(tuple(tok.groupby("repo"))), dict(tuple(oc.groupby("repo")))
    ts, os_ = [], []
    for k, r in enumerate(draw):
        if r in tg:
            ts.append(tg[r].assign(repo=f"{r}#{k}", case=tg[r].case + f"#{k}"))
        os_.append(og[r].assign(repo=f"{r}#{k}"))
    return pd.concat(ts, ignore_index=True), pd.concat(os_, ignore_index=True)


def _load(args):
    import pandas as pd

    tok = pd.read_csv(args.tokens, low_memory=False)
    oc = pd.read_csv(args.outcomes)
    excl = load_exclude(args.exclude, args.split)
    return tok, oc, excl


def point(args) -> None:
    tok, oc, excl = _load(args)
    missing = excl - set(oc.target_id)
    res = compare(tok, oc, excl, full_effects=True)
    res["exclude"] = sorted(excl)
    res["exclude_not_in_split"] = sorted(missing)
    e = tok[tok.target_id.isin(excl)]
    res["excluded_rows"] = {"outcome_rows": int(oc.target_id.isin(excl).sum()),
                            "failing_tokens": int((paired(e).error == 1).sum()),
                            "by_outcome": paired(e)[paired(e).error == 1].outcome
                            .value_counts().to_dict()}  # fmt: skip
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "point.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res["excluded_rows"], indent=1), len(excl), "excluded,",
          len(missing), "not in this split")  # fmt: skip


def boot(args) -> None:
    import warnings

    import numpy as np

    warnings.simplefilter("ignore")
    tok, oc, excl = _load(args)
    rng = np.random.default_rng(args.seed + 1000 * args.task)
    reps = []
    for _ in range(args.reps):
        tb, ob = resample(tok, oc, rng)
        try:
            reps.append(compare(tb, ob, excl))
        except ImportError:
            raise
        except Exception as e:  # noqa: BLE001 - a degenerate draw; counted, not fatal
            reps.append({"error": f"{type(e).__name__}: {e}"[:200]})
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"boot_{args.task:03d}.json").write_text(json.dumps(reps, default=float))
    bad = sum("error" in r for r in reps)
    if bad > len(reps) // 2:  # fail the task so a dependent combine job does not run
        raise SystemExit(f"{bad}/{len(reps)} replicates failed: {reps[0].get('error')}")


def combine(args) -> None:
    import numpy as np

    pt = json.loads((args.out / "point.json").read_text())
    reps = []
    for f in sorted(args.out.glob("boot_*.json")):
        reps += json.loads(f.read_text())
    ok = [r for r in reps if "full" in r]
    rows = []
    for k in pt["full"]:
        if k.endswith("|p") or k not in pt["excluded"]:
            continue
        a, b = pt["full"][k], pt["excluded"][k]
        bt = np.array([[r["full"].get(k, np.nan), r["excluded"].get(k, np.nan)] for r in ok])
        row = {"stat": k, "full": a, "excluded": b, "diff": b - a,
               "p_full": pt["full"].get(k + "|p"), "p_excluded": pt["excluded"].get(k + "|p")}  # fmt: skip
        if len(bt) and np.isfinite(bt).all(axis=1).sum() >= 50:
            v = bt[np.isfinite(bt).all(axis=1)]
            row["n_boot"] = len(v)
            for j, name in ((0, "full"), (1, "excluded")):
                row[f"{name}_ci"] = np.percentile(v[:, j], [2.5, 97.5]).tolist()
            row["diff_ci"] = np.percentile(v[:, 1] - v[:, 0], [2.5, 97.5]).tolist()
        rows.append(row)
    out = {"split": args.split, "exclude": pt["exclude"], "excluded_rows": pt["excluded_rows"],
           "n_boot_ok": len(ok), "n_boot_failed": len(reps) - len(ok), "rows": rows}  # fmt: skip
    (args.out / "sensitivity.json").write_text(json.dumps(out, indent=1, default=float))

    def f(x):
        return "" if x is None else f"{x:.3f}"

    def ci(x):
        return "" if not x else f"[{x[0]:.3f}, {x[1]:.3f}]"

    md = [f"# RQ1 sensitivity: without memorised targets ({args.split})", "",
          (f"Excluded {len(pt['exclude']) - len(pt['exclude_not_in_split'])} targets in this "
           f"split; rows removed: {pt['excluded_rows']}. Bootstrap: {len(ok)} repo-cluster "
           f"replicates ({len(reps) - len(ok)} failed)."), "",
          "| statistic | full [95% CI] | without [95% CI] | difference [95% CI] |",
          "|---|---|---|---|"]  # fmt: skip
    for r in rows:
        if "diff_ci" not in r and not r["stat"].startswith(("n_", "wrongname|n")):
            continue
        md.append(f"| {r['stat']} | {f(r['full'])} {ci(r.get('full_ci'))} | "
                  f"{f(r['excluded'])} {ci(r.get('excluded_ci'))} | "
                  f"{f(r['diff'])} {ci(r.get('diff_ci'))} |")  # fmt: skip
    (args.out / "sensitivity.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m rg5.rq1.sensitivity")
    p.add_argument("cmd", choices=["point", "boot", "combine"])
    p.add_argument("--tokens", type=Path)
    p.add_argument("--outcomes", type=Path)
    p.add_argument("--exclude", type=Path)
    p.add_argument("--split", default="test")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--task", type=int, default=0)
    p.add_argument("--reps", type=int, default=10)
    p.add_argument("--seed", type=int, default=20261124)
    args = p.parse_args(argv)
    {"point": point, "boot": boot, "combine": combine}[args.cmd](args)


if __name__ == "__main__":
    main()
