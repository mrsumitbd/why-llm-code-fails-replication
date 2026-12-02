"""Summaries of the RQ2b causal runs (CPU, numpy only).

attention (rg5.rq2.attention rows): per model, mode, layer window and factor, the mean
effect of the intervention on its metric, the mean effect of the same intervention on
random positions, and their paired difference with a repository-cluster bootstrap CI.
Also the share of tokens whose top-1 is the good token after the intervention.

patching (rg5.rq2.patching rows): per model, cases where the counterfactual helps, the
median recovery per layer for residual / attention / MLP outputs and the first layer where
the median residual recovery reaches 0.5, the heads with the largest mean recovery (with
bootstrap CI), and the share of the clean improvement left after hint knockout per window.

    python -m rg5.rq2.report attention --rows runs/rq2/test/attention \
        --cases runs/rq1/test/cases_attn.jsonl \
        --targets study/targets_test.jsonl --out runs/rq2/test/attention_summary.json
    python -m rg5.rq2.report patching --rows runs/rq2/test/patching \
        --out runs/rq2/test/patching_summary.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

N_BOOT = 2000


def cluster_ci(values, groups, n_boot: int = N_BOOT, seed: int = 0) -> dict:
    """Mean of `values` with a 95% bootstrap CI over clusters (repositories)."""
    import numpy as np

    v = np.asarray(values, dtype=float)
    ok = ~np.isnan(v)
    v, g = v[ok], np.asarray(groups)[ok]
    if len(v) == 0:
        return {"n": 0, "mean": None, "ci95": [None, None]}
    reps = sorted(set(g))
    idx = {r: np.where(g == r)[0] for r in reps}
    rng = np.random.default_rng(seed)
    boots = [v[np.concatenate([idx[r] for r in rng.choice(reps, len(reps))])].mean()
             for _ in range(n_boot)]  # fmt: skip
    return {"n": len(v), "repos": len(reps), "mean": round(float(v.mean()), 4),
            "ci95": [round(float(np.quantile(boots, 0.025)), 4),
                     round(float(np.quantile(boots, 0.975)), 4)]}  # fmt: skip


def _rows(d: Path) -> dict[str, list[dict]]:
    out = {}
    for p in sorted(d.glob("*.jsonl")):
        if p.name == "counterfactuals.jsonl":
            continue
        out[p.stem] = [json.loads(ln) for ln in p.open() if ln.strip()]
    return out


def attention(args) -> None:
    cases = [json.loads(ln) for ln in args.cases.open() if ln.strip()]
    repo_t = {}
    for tp in args.targets or ():
        for ln in tp.open():
            if ln.strip():
                t = json.loads(ln)
                repo_t[t["target_id"]] = t["repo"]
    # rows carry "case" (index into cases); cluster by repository, else by target
    repo_of = [c.get("repo") or repo_t.get(c.get("target_id")) or c.get("target_id") or c["gen_key"]
               for c in cases]  # fmt: skip
    out = {}
    for model, rows in _rows(args.rows).items():
        out[model] = {}
        for mode in ("knockout", "steer"):
            rs = [r for r in rows if r["mode"] == mode]
            if not rs:
                continue
            groups = [repo_of[r["case"]] for r in rs]
            res = {
                "n": len(rs),
                "base_top1_good": round(sum(r["base_top1_good"] for r in rs) / len(rs), 4),
            }
            for key in rs[0]["effects"]:
                eff = [r["effects"][key] for r in rs]
                d = [e["delta"] for e in eff]
                dr = [
                    e["delta_random"] if e["delta_random"] is not None else float("nan")
                    for e in eff
                ]
                res[key] = {
                    "delta": cluster_ci(d, groups),
                    "delta_random": cluster_ci(dr, groups),
                    "delta_minus_random": cluster_ci(
                        [a - b for a, b in zip(d, dr, strict=True)], groups
                    ),
                    "top1_good": round(sum(e["top1_good"] for e in eff) / len(eff), 4),
                }
            out[model][mode] = res
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1))
    print(json.dumps(out)[:4000])


def patching(args) -> None:
    import numpy as np

    out = {}
    for model, rows in _rows(args.rows).items():
        helped = [r for r in rows if "recovery" in r]
        res = {"cases": len(rows), "helps": len(helped),
               "clean_top1_correct": sum(r["clean_top1_is_correct"] for r in rows)}  # fmt: skip
        if helped:
            groups = [r.get("repo") or r["gen_key"] for r in helped]
            for kind in ("resid", "attn", "mlp"):
                M = np.array([r["recovery"][kind] for r in helped], dtype=float)
                med = np.median(M, 0)
                res[f"{kind}_median"] = [round(float(x), 3) for x in med]
            med = res["resid_median"]
            L = len(med)
            res["resid_crosses_half_at"] = next((i for i, x in enumerate(med) if x >= 0.5), None)
            res["n_layers"] = L
            Hm = np.array([r["recovery"]["head"] for r in helped], dtype=float)  # [n, L, H]
            mean = Hm.mean(0)
            order = np.argsort(-mean, axis=None)[: args.top]
            top = list(zip(*np.unravel_index(order, mean.shape), strict=True))
            res["top_heads"] = [{"layer": int(i), "head": int(h),
                                 **cluster_ci(Hm[:, i, h], groups)} for i, h in top]  # fmt: skip
            res["head_mean_max"] = round(float(mean.max()), 4)
            ko = [r for r in helped if "hint_knockout_remaining" in r]
            if ko:
                g2 = [r.get("repo") or r["gen_key"] for r in ko]
                res["hint_knockout_remaining"] = {
                    w: cluster_ci([r["hint_knockout_remaining"][w] for r in ko], g2)
                    for w in ko[0]["hint_knockout_remaining"]
                }
            by_prompt = {}
            for flag in (True, False):
                sub = [r for r in helped if r["correct_in_prompt"] == flag]
                if sub:
                    M = np.array([r["recovery"]["resid"] for r in sub], dtype=float)
                    m = np.median(M, 0)
                    by_prompt["in_prompt" if flag else "absent"] = {
                        "n": len(sub),
                        "resid_crosses_half_at": next(
                            (i for i, x in enumerate(m) if x >= 0.5), None
                        ),
                    }
            res["by_correct_in_prompt"] = by_prompt
        out[model] = res
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1))
    print(json.dumps(out)[:4000])


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m rg5.rq2.report")
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("attention")
    a.add_argument("--rows", type=Path, required=True, help="dir of <model>.jsonl")
    a.add_argument("--cases", type=Path, required=True, help="cases_attn.jsonl (repo per gen)")
    a.add_argument("--targets", type=Path, nargs="*", help="targets jsonl (target -> repo)")
    a.add_argument("--out", type=Path, required=True)
    b = sub.add_parser("patching")
    b.add_argument("--rows", type=Path, required=True, help="dir of <model>.jsonl")
    b.add_argument("--out", type=Path, required=True)
    b.add_argument("--top", type=int, default=10)
    args = p.parse_args(argv)
    {"attention": attention, "patching": patching}[args.cmd](args)


if __name__ == "__main__":
    main()
