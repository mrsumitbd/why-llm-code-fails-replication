"""RQ4 sensitivity: headline numbers without targets whose original code is memorised.

RQ5's memorisation scan (study/memorised_targets.csv; 11 of the 1,266 frozen test/dev
targets contain a span of 50+ StarCoder2 tokens found verbatim in The Stack) asks whether
RQ4's results lean on targets the models may have seen. For every headline comparison we
compute the estimate on all targets and on the targets that remain after dropping the
memorised ones, and the change between the two with a 95% bootstrap CI: repositories are
resampled once per replicate and both estimates are computed on the same resample, so the
interval is for the change itself.

Headline comparisons:
- steering arms vs the no-edit run (test and dev): pass-rate difference, fixes, breaks;
- LoRA variants vs the base generation (test);
- probe-triggered context (test and dev): net fixes - breaks on triggered targets, and the
  one-sided permutation p against within-model random triggers of the same rate.

    python -m rg5.rq4.sensitivity --work $RG5_WORK --memorised $RG5_WORK/rq5/memorised_targets.json \
        --out $RG5_WORK/rq4/report/sensitivity_memorised.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

N_BOOT = 2000


def boot_delta(units: list[tuple[str, str, float]], drop: set[str], stat, seed: int = 0) -> dict:
    """units: (repo, target_id, value...) rows; stat(rows) -> number. Change excl - full
    with a repository bootstrap (same resample for both)."""
    import numpy as np

    repos = sorted({u[0] for u in units})
    by = {r: [u for u in units if u[0] == r] for r in repos}
    full = stat(units)
    excl = stat([u for u in units if u[1] not in drop])
    rng = np.random.default_rng(seed)
    deltas = []
    for _ in range(N_BOOT):
        rs = [by[r] for r in rng.choice(repos, len(repos))]
        rows = [u for grp in rs for u in grp]
        a = stat(rows)
        b = stat([u for u in rows if u[1] not in drop])
        deltas.append(b - a)
    return {"full": round(full, 4), "excluded": round(excl, 4), "delta": round(excl - full, 4),
            "delta_ci95": [round(float(np.quantile(deltas, 0.025)), 4),
                           round(float(np.quantile(deltas, 0.975)), 4)]}  # fmt: skip


def paired(ev_ctrl: dict, ev_arm: dict) -> list:
    """(repo, target_id, model, ctrl_pass, arm_pass) for keys in both."""
    out = []
    for k, a in ev_arm.items():
        c = ev_ctrl.get(k)
        if c is not None:
            out.append((a["repo"], a["target_id"], a["model"], c["outcome"] == "pass", a["outcome"] == "pass"))
    return out


def diff_stat(rows):
    return sum(r[4] - r[3] for r in rows) / max(1, len(rows))


def counts(rows):
    return {"n": len(rows), "fixes": sum(r[4] and not r[3] for r in rows),
            "breaks": sum(r[3] and not r[4] for r in rows)}  # fmt: skip


def permutation(net, trig, models, n=10000, seed=0) -> float:
    import numpy as np

    rng = np.random.default_rng(seed)
    obs = net[trig].sum()
    null = np.empty(n)
    for i in range(n):
        sel = np.zeros(len(net), bool)
        for m in np.unique(models):
            idx = np.where(models == m)[0]
            sel[rng.choice(idx, trig[idx].sum(), replace=False)] = True
        null[i] = net[sel].sum()
    return float((1 + (null >= obs).sum()) / (1 + n))


def run(args) -> None:
    import numpy as np

    from rg5.rq4.report import load_evals, load_events

    W = args.work
    mem = json.loads(args.memorised.read_text())
    drop = {m["target_id"] for m in mem}
    out: dict = {"memorised": sorted(drop), "n_memorised": len(drop), "steering": {}, "lora": {},
                 "trigger": {}}  # fmt: skip

    for split in ("test", "dev"):
        ev = load_evals([W / f"rq4/evals/targets_{split}"])
        conds = sorted({c for c, _, _ in ev if c.startswith("rq4_") and c != "rq4_detect" and "lora" not in c})
        ctrl = {(m, t): r for (c, m, t), r in ev.items() if c == "rq4_detect"}
        for cond in conds:
            arm = {(m, t): r for (c, m, t), r in ev.items() if c == cond}
            rows = paired(ctrl, arm)
            if not rows:
                continue
            res = boot_delta(rows, drop, diff_stat)
            res |= {"counts_full": counts(rows), "counts_excluded": counts([r for r in rows if r[1] not in drop]),
                    "dropped_pairs": sum(r[1] in drop for r in rows)}  # fmt: skip
            out["steering"][f"{split}:{cond}"] = res
            print(split, cond, res, flush=True)

    base = load_evals([W / "study/evals/targets_test"])
    ev = load_evals([W / "rq4/evals/targets_test"])
    ctrl = {(m, t): r for (c, m, t), r in base.items() if c == "none"}
    for cond in sorted({c for c, _, _ in ev if "lora" in c}):
        arm = {(m, t): r for (c, m, t), r in ev.items() if c == cond}
        rows = paired(ctrl, arm)
        res = boot_delta(rows, drop, diff_stat)
        res |= {"counts_full": counts(rows), "counts_excluded": counts([r for r in rows if r[1] not in drop]),
                "dropped_pairs": sum(r[1] in drop for r in rows)}  # fmt: skip
        out["lora"][cond] = res
        print("test", cond, res, flush=True)

    events = load_events([W / "rq4/generations/rq4_detect"])
    for split in ("test", "dev"):
        base = load_evals([W / f"study/evals/targets_{split}"])
        ctx = load_evals([W / f"rq3/evals/targets_{split}"])
        for cond in ("kag", "kag+cag+rag", "kag+rag", "kag+cag", "rag", "cag", "cag+rag", "oracle"):
            keys = [(m, t) for (c, m, t) in base if c == "none" and (cond, m, t) in ctx
                    and ("rq4_detect", m, t) in events]  # fmt: skip
            if not keys:
                continue
            res = {}
            for name, ks in (("full", keys), ("excluded", [k for k in keys if k[1] not in drop])):
                b = np.array([base[("none", m, t)]["outcome"] == "pass" for m, t in ks])
                a = np.array([ctx[(cond, m, t)]["outcome"] == "pass" for m, t in ks])
                net = (a & ~b).astype(int) - (~a & b).astype(int)
                trig = np.array([any((x.get("probe") or 0) >= args.threshold
                                     for x in events[("rq4_detect", m, t)]["events"]) for m, t in ks])  # fmt: skip
                models = np.array([m for m, _ in ks])
                res[name] = {"pairs": len(ks), "triggered": int(trig.sum()),
                             "fixes": int(((a & ~b) & trig).sum()), "breaks": int(((~a & b) & trig).sum()),
                             "net": int(net[trig].sum()), "p_one_sided": round(permutation(net, trig, models), 4)}  # fmt: skip
            res["dropped_pairs"] = res["full"]["pairs"] - res["excluded"]["pairs"]
            res["dropped_triggered"] = res["full"]["triggered"] - res["excluded"]["triggered"]
            out["trigger"][f"{split}:{cond}"] = res
            print(split, cond, res, flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1))


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m rg5.rq4.sensitivity")
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--memorised", type=Path, required=True)
    p.add_argument("--threshold", type=float, default=0.47)
    p.add_argument("--out", type=Path, required=True)
    run(p.parse_args(argv))


if __name__ == "__main__":
    main()
