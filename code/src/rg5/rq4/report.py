"""RQ4 outcome report: does each repair arm pass more tests than its paired control?

`arms` pairs every arm with its control on the same (model, target): the HF-backend run
that never edits (rq4_detect) for the generation-time arms, the vLLM greedy run for LoRA
and probe-triggered retrieval. Per model and pooled: pass rates, fixes (control fails, arm
passes) and breaks, an exact McNemar test on the discordant pairs (Bonferroni over arms x
models is applied by the reader of the table; the raw p is reported), the pass-rate
difference with a 95% repository-bootstrap CI, AttributeError counts, and for steered arms
how often the gate fired, how often the edit changed the token, and how many targets were
touched at all. Targets an arm never touched must come out identical to the control; the
count that does not ("untouched_differs") checks the pipeline.

`retrieval` builds the probe-triggered retrieval arm (RQ4b) offline: a target whose
no-edit run fires the probe anywhere takes its outcome under an RQ3 context condition,
other targets keep the plain greedy outcome. The same with a random trigger at the same
rate and with the log-prob trigger are its controls.

    python -m rg5.rq4.report arms --evals $RG5_WORK/rq4/evals/targets_dev.jsonl \
        --gens $RG5_WORK/rq4/generations/* --control rq4_detect --out runs/rq4/dev_arms.json
"""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path


def mcnemar_p(b: int, c: int) -> float:
    """Exact two-sided McNemar (binomial on the discordant pairs)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * p)


def load_evals(paths: list[Path]) -> dict:
    """(condition, model, target_id) -> eval row (latest wins)."""
    out = {}
    for p in paths:
        files = sorted(p.glob("*.jsonl")) if p.is_dir() else [p]
        for f in files:
            for ln in f.open():
                if ln.strip():
                    r = json.loads(ln)
                    out[(r.get("condition", "none"), r["model"], r["target_id"])] = r
    return out


def load_events(dirs: list[Path]) -> dict:
    """(condition, model, target_id) -> steer events (all parts of a class concatenated)."""
    out: dict = {}
    for d in dirs:
        for f in sorted(d.glob("*/*.jsonl")):
            for ln in f.open():
                try:
                    g = json.loads(ln)
                except json.JSONDecodeError:
                    continue
                if g.get("backend") != "steer":
                    continue
                ev = list(g.get("steer_events") or [])
                for part in g.get("parts") or []:
                    ev += part.get("steer_events") or []
                out[(g["condition"], g["model"], g["target_id"])] = {
                    "events": ev, "completion": g.get("completion")}
    return out


def compare(pairs: list[tuple[dict, dict]], events: dict | None = None) -> dict:
    from rg5.rq2.report import cluster_ci

    if not pairs:
        return {"n": 0}
    pc = [c["outcome"] == "pass" for c, _ in pairs]
    pa = [a["outcome"] == "pass" for _, a in pairs]
    fix = sum(a and not c for c, a in zip(pc, pa, strict=True))
    brk = sum(c and not a for c, a in zip(pc, pa, strict=True))
    out = {"n": len(pairs), "pass_control": round(sum(pc) / len(pc), 4),
           "pass_arm": round(sum(pa) / len(pa), 4), "fixes": fix, "breaks": brk,
           "mcnemar_p": round(mcnemar_p(fix, brk), 4),
           "diff": cluster_ci([float(a) - float(c) for c, a in zip(pc, pa, strict=True)],
                              [c["repo"] for c, _ in pairs]),
           "attributeerror_control": sum(c.get("exception") == "AttributeError" for c, _ in pairs),
           "attributeerror_arm": sum(a.get("exception") == "AttributeError" for _, a in pairs)}  # fmt: skip
    if events is not None:
        ev = [events.get(k) for k in [(a["condition"], a["model"], a["target_id"]) for _, a in pairs]]
        evs = [e["events"] if e else [] for e in ev]
        fired = [sum(x.get("fired", False) for x in e) for e in evs]
        changed = [sum(bool(x.get("changed")) or bool(x.get("hint")) or bool(x.get("changed_more"))
                       for x in e) for e in evs]
        touched = [c > 0 for c in changed]
        same = [c.get("generated") == a.get("generated") for c, a in pairs]
        out |= {"decision_points": sum(len(e) for e in evs), "fired": sum(fired),
                "changed": sum(changed), "targets_touched": sum(touched),
                "untouched_differs": sum((not t) and (not s) for t, s in zip(touched, same, strict=True)),
                "touched": compare([p for p, t in zip(pairs, touched, strict=True) if t])
                if any(touched) else {"n": 0}}  # fmt: skip
    return out


def arms(args) -> None:
    ev_rows = load_evals(args.evals)
    events = load_events(args.gens)
    models = sorted({m for _, m, _ in ev_rows})
    conds = sorted({c for c, _, _ in ev_rows if c != args.control and c.startswith("rq4_")})
    out: dict = {"control": args.control, "arms": {}}
    for cond in conds:
        res, pooled = {}, []
        for m in models:
            pairs = [(ev_rows[(args.control, m, t)], r) for (c, mm, t), r in ev_rows.items()
                     if c == cond and mm == m and (args.control, m, t) in ev_rows]  # fmt: skip
            if pairs:
                res[m] = compare(pairs, events)
                pooled += pairs
        res["pooled"] = compare(pooled, events)
        out["arms"][cond] = res
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1))
    for cond, res in out["arms"].items():
        p = res["pooled"]
        print(f"{cond}: n={p['n']} pass {p['pass_control']}->{p['pass_arm']} "
              f"fix {p['fixes']} break {p['breaks']} p={p['mcnemar_p']} "
              f"touched {p.get('targets_touched')} untouched_differs {p.get('untouched_differs')}")


def retrieval(args) -> None:
    """Probe-triggered retrieval, offline, from the no-edit run's probe and RQ3 outcomes."""
    base = load_evals(args.base_evals)
    ctx = load_evals(args.context_evals)
    events = load_events(args.gens)
    rng = random.Random(args.seed)
    out: dict = {"condition": args.condition, "threshold": args.threshold, "models": {}}
    keys = [(m, t) for (c, m, t) in base if c == "none" and (args.condition, m, t) in ctx
            and (args.detect, m, t) in events]  # fmt: skip
    trig = {}
    for m, t in keys:
        ev = events[(args.detect, m, t)]["events"]
        trig[(m, t)] = {"probe": any((x.get("probe") or 0) > args.threshold for x in ev),
                        "logprob": any(x.get("p", 1) < args.logprob_threshold for x in ev)}  # fmt: skip
    rate = sum(v["probe"] for v in trig.values()) / max(1, len(trig))
    for m, t in keys:
        trig[(m, t)]["random"] = rng.random() < rate
    # log-prob trigger matched to the probe's rate: the targets with the least confident
    # decision point, as many as the probe triggers
    k = sum(v["probe"] for v in trig.values())
    minp = {mt: min((x.get("p", 1.0) for x in events[(args.detect, *mt)]["events"]), default=1.0)
            for mt in keys}  # fmt: skip
    low = set(sorted(keys, key=lambda mt: minp[mt])[:k])
    for mt in keys:
        trig[mt]["logprob"] = mt in low
    for name in ("probe", "random", "logprob", "always"):
        res, pooled = {}, []
        for m in sorted({m for m, _ in keys}):
            pairs = []
            for mm, t in keys:
                if mm != m:
                    continue
                c = base[("none", m, t)]
                use = True if name == "always" else trig[(m, t)][name]
                pairs.append((c, ctx[(args.condition, m, t)] if use else c))
            res[m] = compare(pairs)
            res[m]["triggered"] = sum(name == "always" or trig[(m, t)][name] for mm, t in keys if mm == m)
            pooled += pairs
        res["pooled"] = compare(pooled)
        out["models"][name] = res
    out["probe_trigger_rate"] = round(rate, 4)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1))
    for name, res in out["models"].items():
        p = res["pooled"]
        print(f"{name}: pass {p['pass_control']}->{p['pass_arm']} fix {p['fixes']} break {p['breaks']} p={p['mcnemar_p']}")


def lora(args) -> None:
    """LoRA arms on the repository targets: each variant vs the base generation (paired), and
    each pair of variants against each other on the same targets."""
    base = load_evals(args.base_evals)
    arm = load_evals(args.evals)
    variants = sorted({c for c, _, _ in arm if c.startswith("rq4_lora_")})
    models = sorted({m for _, m, _ in arm})
    out: dict = {"vs_base": {}, "between": {}}
    for v in variants:
        res, pooled = {}, []
        for m in models:
            pairs = [(base[("none", m, t)], r) for (c, mm, t), r in arm.items()
                     if c == v and mm == m and ("none", m, t) in base]  # fmt: skip
            res[m] = compare(pairs)
            pooled += pairs
        res["pooled"] = compare(pooled)
        out["vs_base"][v] = res
    for i, a in enumerate(variants):
        for b in variants[i + 1 :]:
            pairs = [(arm[(a, m, t)], arm[(b, m, t)]) for (c, m, t) in arm
                     if c == a and (b, m, t) in arm]  # fmt: skip
            out["between"][f"{a}|{b}"] = compare(pairs)  # 'control' = a, 'arm' = b
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1))
    for k, r in out["between"].items():
        print(f"{k}: {r['pass_control']}->{r['pass_arm']} diff {r['diff']} p={r['mcnemar_p']}")


def general(args) -> None:
    """HumanEval + MBPP, each LoRA variant vs its base model on the same problems: paired
    difference with a 95% bootstrap CI over problems and an exact McNemar test."""
    import numpy as np

    rows: dict = {}
    for f in sorted(args.results.glob("*.jsonl")):
        for ln in f.open():
            r = json.loads(ln)
            rows[(r["model"], r["tag"], r["bench"], r["id"])] = bool(r["passed"])
    out: dict = {}
    rng = np.random.default_rng(0)
    for m in sorted({k[0] for k in rows}):
        for tag in sorted({k[1] for k in rows if k[0] == m and k[1] != "base"}):
            for bench in ("humaneval", "mbpp", "both"):
                keys = [k for k in rows if k[0] == m and k[1] == "base"
                        and (bench == "both" or k[2] == bench) and (m, tag, k[2], k[3]) in rows]  # fmt: skip
                if not keys:
                    continue
                b = np.array([rows[k] for k in keys], float)
                a = np.array([rows[(m, tag, k[2], k[3])] for k in keys], float)
                d = a - b
                boots = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
                fix, brk = int(((a == 1) & (b == 0)).sum()), int(((a == 0) & (b == 1)).sum())
                out.setdefault(m, {}).setdefault(tag, {})[bench] = {
                    "n": len(d), "base": round(float(b.mean()), 4), "lora": round(float(a.mean()), 4),
                    "diff": round(float(d.mean()), 4),
                    "ci95": [round(float(np.quantile(boots, 0.025)), 4), round(float(np.quantile(boots, 0.975)), 4)],
                    "fixes": fix, "breaks": brk, "mcnemar_p": round(mcnemar_p(fix, brk), 4)}  # fmt: skip
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1))
    for m, tags in out.items():
        for tag, r in tags.items():
            x = r["both"]
            print(f"{m} {tag}: {x['base']}->{x['lora']} diff {x['diff']:+.3f} {x['ci95']} p={x['mcnemar_p']}")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m rg5.rq4.report")
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("arms")
    a.add_argument("--evals", type=Path, nargs="+", required=True)
    a.add_argument("--gens", type=Path, nargs="+", required=True)
    a.add_argument("--control", default="rq4_detect")
    a.add_argument("--out", type=Path, required=True)
    r = sub.add_parser("retrieval")
    r.add_argument("--base-evals", type=Path, nargs="+", required=True, help="main-study evals")
    r.add_argument("--context-evals", type=Path, nargs="+", required=True, help="RQ3 evals")
    r.add_argument("--condition", required=True, help="RQ3 condition used on trigger")
    r.add_argument("--gens", type=Path, nargs="+", required=True, help="rq4_detect generations")
    r.add_argument("--detect", default="rq4_detect")
    r.add_argument("--threshold", type=float, default=0.3)
    r.add_argument("--logprob-threshold", type=float, default=0.5)
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--out", type=Path, required=True)
    lo = sub.add_parser("lora")
    lo.add_argument("--base-evals", type=Path, nargs="+", required=True)
    lo.add_argument("--evals", type=Path, nargs="+", required=True)
    lo.add_argument("--out", type=Path, required=True)
    ge = sub.add_parser("general")
    ge.add_argument("--results", type=Path, required=True)
    ge.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)
    {"arms": arms, "retrieval": retrieval, "lora": lora, "general": general}[args.cmd](args)


if __name__ == "__main__":
    main()
