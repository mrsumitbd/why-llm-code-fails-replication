"""RQ3 same-token report: summarise rg5.rq3.sametoken rows per model and condition.

For error tokens (and their controls), per condition:

- effect: change of the gap (logit(reference) - logit(emitted), or the emitted token's
  log-probability when there is no reference) against the "none" prompt, and against the
  noise prompt of the same amount (noise1 for one segment, noise2 for pairs, noise3 for
  all three); share of tokens whose top-1 changes (moved) and share where the reference
  becomes top-1 (fixed);
- RQ3c decomposition (tokens with a reference): coverage (the reference text occurs in
  an inserted segment), uptake (late-layer source attribution from the segments is
  positive, i.e. reading the context pushes toward the reference), override (fixed);
- where the model reads: late-layer source attribution and attention mass per prompt part;
  for combinations, which segment carries the attribution;
- when: first layer from which the reference stays ahead of the emitted token (logit or
  tuned lens), first layer where residual patching recovers half of the change;
- whether a change is caused by the context: knockout of all context in all layers brings
  the emitted token back to top-1, or leaves less than half of the change.

Intervals: 95% bootstrap over repositories (2,000 resamples).

    python -m rg5.rq3.report --rows runs/rq3/dev/sametoken --cases runs/rq3/dev/cases.jsonl \
        --contexts runs/rq3/contexts_dev.jsonl --out runs/rq3/dev/sametoken_summary.json
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

N_BOOT = 2000
LEVEL = 0.95  # CI level; --ci-level sets a Bonferroni-adjusted level for simultaneous intervals
SEGS = ("rag", "cag", "kag", "oracle", "noise")


def noise_for(cond: str) -> str | None:
    if cond in ("none", "oracle") or cond.startswith("noise"):
        return None
    k = cond.split(":")[-1].count("+") + 1
    return f"noise{k}"


def boot(values, groups, n_boot: int | None = None, seed: int = 0) -> dict:
    import numpy as np

    n_boot = n_boot or N_BOOT

    v = np.asarray(values, dtype=float)
    g = np.asarray(groups)
    ok = ~np.isnan(v)
    v, g = v[ok], g[ok]
    if len(v) == 0:
        return {"n": 0}
    reps = sorted(set(g))
    by = {r: v[g == r] for r in reps}
    rng = np.random.default_rng(seed)
    means = []
    for _ in range(n_boot):
        pick = rng.choice(len(reps), len(reps))
        x = np.concatenate([by[reps[i]] for i in pick])
        means.append(x.mean())
    tail = 100 * (1 - LEVEL) / 2
    lo, hi = np.percentile(means, [tail, 100 - tail])
    return {"n": int(len(v)), "repos": len(reps), "mean": round(float(v.mean()), 4),
            "ci95": [round(float(lo), 4), round(float(hi), 4)]}  # fmt: skip


def stay_ahead(lens: dict, emitted: int, ref: int | None, kind: str) -> int | None:
    """First layer from which the reference's lens log-prob stays above the emitted one."""
    if ref is None or kind not in lens:
        return None
    a, b = lens[kind].get(str(ref)), lens[kind].get(str(emitted))
    if not a or not b:
        return None
    L = len(a)
    for i in range(L):
        if all(a[j] > b[j] for j in range(i, L)):
            return i
    return None


def first_half(curve) -> int | None:
    if not curve:
        return None
    return next((i for i, x in enumerate(curve) if x is not None and x >= 0.5), None)


def present(text: str, name: str | None) -> bool:
    if not name or not name.strip():
        return False
    n = name.strip()
    if re.fullmatch(r"\w+", n):
        return re.search(rf"(?<!\w){re.escape(n)}(?!\w)", text) is not None
    return n in text


def metric(r: dict) -> float:
    """Higher is better for the error token: logit(reference) - logit(emitted) when the
    reference is known, otherwise minus the emitted token's log-probability."""
    return r["gap"] if r.get("reference_id") is not None else -r["lp_emitted"]


def summarise(rows: list[dict], cases: dict, ctx: dict, repo_of: dict, subset: str = "all") -> dict:
    import numpy as np

    by = defaultdict(dict)  # (model, case, role) -> cond -> row
    for r in rows:
        by[(r["model"], r["case"], r["role"])][r["cond"]] = r
    out: dict = {}
    for model in sorted({k[0] for k in by}):
        res: dict = {}
        conds = sorted({c for k, v in by.items() if k[0] == model for c in v})
        for role in ("error", "control"):
            for cond in conds:
                if cond == "none":
                    continue
                d_none, d_noise, moved, fixed, grp = [], [], [], [], []
                d_wrong, d_right, up_mag = [], [], []
                cov, upt, fix_r, src_late, mass_late, carry = [], [], [], defaultdict(list), defaultdict(list), defaultdict(int)
                when_lens, when_patch, ko_back, ko_rem = [], [], [], []
                for (m, case, rl), cs in by.items():
                    if m != model or rl != role or cond not in cs or "none" not in cs:
                        continue
                    r, r0 = cs[cond], cs["none"]
                    has_ref = r.get("reference_id") is not None
                    if (subset == "ref" and not has_ref) or (subset == "noref" and has_ref):
                        continue
                    repo = repo_of.get(r["target_id"], "?")
                    grp.append(repo)
                    d_none.append(metric(r) - metric(r0))
                    d_wrong.append(r["lp_emitted"] - r0["lp_emitted"])
                    d_right.append(r["lp_reference"] - r0["lp_reference"]
                                   if has_ref and r.get("lp_reference") is not None
                                   and r0.get("lp_reference") is not None else np.nan)  # fmt: skip
                    nz = noise_for(cond)
                    d_noise.append(metric(r) - metric(cs[nz]) if nz and nz in cs else np.nan)
                    moved.append(float(r["top1"] != r["emitted"]))
                    ref = r.get("reference_id")
                    fixed.append(float(ref is not None and r["top1"] == ref) if ref is not None else np.nan)
                    L = len(r["src"])
                    late = range(2 * L // 3, L)
                    names = r["groups"]
                    for gi, gname in enumerate(names):
                        src_late[gname].append((sum(r["src"][i][gi] for i in late), repo))
                        mass_late[gname].append(sum(r["mass"][i][gi] for i in late) / len(late))
                    segs_in = [g for g in names if g in SEGS]
                    if role == "error" and ref is not None:
                        c = cases.get((model, case), {})
                        seg_text = ctx.get(r["target_id"], {})
                        here = [g for g in segs_in if present(seg_text.get(g, ""), c.get("reference"))]
                        cov.append(float(bool(here)))
                        up = sum(sum(r["src"][i][names.index(g)] for i in late) for g in segs_in)
                        upt.append(float(up > 0) if here else np.nan)
                        up_mag.append(up if here else np.nan)
                        fix_r.append(float(r["top1"] == ref) if here else np.nan)
                    if r.get("moved") and segs_in:
                        best = max(segs_in, key=lambda g: sum(r["src"][i][names.index(g)] for i in late))
                        carry[best] += 1
                    when_lens.append(stay_ahead(r.get("lens", {}), r["emitted"], ref,
                                                "tuned" if "tuned" in r.get("lens", {}) else "logit")
                                     if r["top1"] != r["emitted"] else None)  # fmt: skip
                    when_patch.append(first_half(r.get("patch_recovery")))
                    ko = r.get("knockout", {}).get("context@all")
                    if ko:
                        ko_back.append(float(ko["emitted_top1"]))
                        ko_rem.append(ko["remaining"] if ko["remaining"] is not None else np.nan)
                if not grp:
                    continue
                e = {
                    "delta_vs_none": boot(d_none, grp),
                    "delta_vs_noise": boot(d_noise, grp),
                    "dlp_wrong": boot(d_wrong, grp),
                    "dlp_right": boot(d_right, grp),
                    "moved": boot(moved, grp),
                    "fixed": boot(fixed, grp),
                    "late_src": {g: boot([x for x, _ in v], [y for _, y in v])
                                 for g, v in src_late.items()},
                    "late_mass": {g: round(float(np.mean(v)), 4) for g, v in mass_late.items()},
                    "carrier_of_moved": dict(carry),
                    "lens_stay_ahead_layer": [x for x in when_lens if x is not None],
                    "patch_half_layer": [x for x in when_patch if x is not None],
                    "knockout_all_context": {"n": len(ko_back),
                                             "emitted_back_top1": round(float(np.mean(ko_back)), 4) if ko_back else None,
                                             "remaining_median": round(float(np.nanmedian(ko_rem)), 4) if ko_rem else None},
                }  # fmt: skip
                if role == "error":
                    e["decomposition"] = {
                        "coverage": round(float(np.mean(cov)), 4) if cov else None,
                        "uptake_logits_given_coverage": round(float(np.nanmean(up_mag)), 4) if np.any(~np.isnan(up_mag)) else None,
                        "uptake_given_coverage": round(float(np.nanmean(upt)), 4) if np.any(~np.isnan(upt)) else None,
                        "fixed_given_coverage": round(float(np.nanmean(fix_r)), 4) if np.any(~np.isnan(fix_r)) else None,
                        "n_with_reference": len(cov),
                    }  # fmt: skip
                res[f"{role}:{cond}"] = e
        out[model] = res
    return out


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m rg5.rq3.report")
    p.add_argument("--rows", type=Path, required=True, help="dir of <model>*.jsonl")
    p.add_argument("--cases", type=Path, required=True)
    p.add_argument("--contexts", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--ci-level", type=float, default=0.95,
                   help="interval level (key stays ci95), e.g. 1 - 0.05/m for Bonferroni")
    p.add_argument("--n-boot", type=int, default=2000)
    a = p.parse_args(argv)
    globals().update(LEVEL=a.ci_level, N_BOOT=a.n_boot)
    rows = []
    for f in sorted(a.rows.glob("*.jsonl")):
        model = f.stem.split("_")[0]
        for ln in f.open():
            if ln.strip():
                r = json.loads(ln)
                r["model"] = model
                rows.append(r)
    cases, n = {}, defaultdict(int)
    for ln in a.cases.open():
        c = json.loads(ln)
        cases[(c["model"], n[c["model"]])] = c
        n[c["model"]] += 1
    ctx, repo_of = {}, {}
    for ln in a.contexts.open():
        r = json.loads(ln)
        repo_of[r["target_id"]] = r["repo"]
        ctx[r["target_id"]] = r.get("segments", {})
    full = {sub: summarise(rows, cases, ctx, repo_of, sub) for sub in ("ref", "noref", "all")}
    a.out.write_text(json.dumps(full, indent=1))
    res = full["ref"]
    print(json.dumps({m: {k: {"d_none": v["delta_vs_none"].get("mean"),
                              "d_noise": v["delta_vs_noise"].get("mean"),
                              "moved": v["moved"].get("mean"), "fixed": v["fixed"].get("mean")}
                          for k, v in r.items() if k.startswith("error")} for m, r in res.items()},
                     indent=1))  # fmt: skip


if __name__ == "__main__":
    main()
