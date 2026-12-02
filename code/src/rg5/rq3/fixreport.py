"""RQ3 fix/break attribution report: summarise rg5.rq3.fixattr rows.

At the first token where a condition C's free generation leaves the file-only generation
(C0), rows compare three prompts (none, C, matched noise) on the gap logit(C's token) -
logit(C0's token). Per model and kind (fix: fail -> pass under C; break: pass -> fail;
neutral: code changed, outcome did not):

- flip: under C's prompt C's token is top-1 (sanity check of the replay);
- noise_flip: matched noise alone also makes C's token top-1 (the divergence does not need
  this content: any extra code would do);
- ko_back: knocking out all of C's context in all layers brings C0's token back to top-1
  (the divergence is caused by reading the context);
- late source attribution per prompt part (which part pushes toward C's token);
- carrier: the segment with the largest late attribution (for combinations);
- copied: the line C wrote at the divergence occurs verbatim in one of C's segments;
- patch_half_layer: first layer where patching C's residual into the none run recovers
  half the gap change.

Intervals: 95% bootstrap over repositories.

    python -m rg5.rq3.fixreport --root runs/rq3/test/fixattr --contexts runs/rq3/contexts_test.jsonl \
        --out runs/rq3/test/fixattr_summary.json
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from rg5.rq3.report import boot, first_half

SEGS = ("rag", "cag", "kag", "oracle", "noise")
KINDS = ("fix", "break", "neutral")


def load(root: Path, repo_of: dict):
    """Per model: list of dicts {case meta, rows by cond}."""
    out = defaultdict(list)
    for mdir in sorted(p for p in root.iterdir() if p.is_dir()):
        model = mdir.name
        for cf in sorted(mdir.glob("*.jsonl")):
            cond = cf.stem
            cases = [json.loads(ln) for ln in cf.open() if ln.strip()]
            rows = defaultdict(dict)
            rdir = mdir / f"rows_{cond}"
            for rf in rdir.glob("*.jsonl") if rdir.exists() else []:
                for ln in rf.open():
                    if ln.strip():
                        r = json.loads(ln)
                        rows[r["case"]][r["cond"]] = r
            for n, c in enumerate(cases):
                if n in rows and "none" in rows[n] and cond in rows[n]:
                    out[model].append({"meta": c, "cond": cond, "rows": rows[n],
                                       "repo": repo_of.get(c["target_id"], "?")})  # fmt: skip
    return out


def late_sum(r, g, late):
    names = r["groups"]
    return sum(r["src"][i][names.index(g)] for i in late) if g in names else float("nan")


def summarise(items: list[dict], by_cond: bool = False) -> dict:
    import numpy as np

    groups = defaultdict(list)
    for it in items:
        key = (it["meta"]["error_class"], it["cond"]) if by_cond else it["meta"]["error_class"]
        groups[key].append(it)
    out = {}
    for key, its in sorted(groups.items(), key=lambda kv: str(kv[0])):
        flip, nflip, kob, copied, grp, d_c, d_n, half = [], [], [], [], [], [], [], []
        src = defaultdict(list)
        carry = defaultdict(int)
        for it in its:
            cond, rs = it["cond"], it["rows"]
            r0, r = rs["none"], rs[cond]
            nz = next((k for k in rs if k.startswith("noise") and k != cond), None)
            grp.append(it["repo"])
            ref = r["reference_id"]
            flip.append(float(r["top1"] == ref))
            nflip.append(float(rs[nz]["top1"] == ref) if nz else np.nan)
            d_c.append(r["gap"] - r0["gap"])
            d_n.append(rs[nz]["gap"] - r0["gap"] if nz else np.nan)
            ko = r.get("knockout", {}).get("context@all")
            kob.append(float(ko["emitted_top1"]) if ko else np.nan)
            copied.append(float(bool(it["meta"].get("copied_from"))))
            h = first_half(r.get("patch_recovery"))
            half.append(np.nan if h is None else h)
            L = len(r["src"])
            late = range(2 * L // 3, L)
            for g in r["groups"]:
                src[g].append((late_sum(r, g, late), it["repo"]))
            segs = [g for g in r["groups"] if g in SEGS]
            if segs:
                carry[max(segs, key=lambda g: late_sum(r, g, late))] += 1
        out[str(key)] = {
            "n": len(its),
            "flip_under_C": boot(flip, grp),
            "flip_under_noise": boot(nflip, grp),
            "gap_change_C": boot(d_c, grp),
            "gap_change_noise": boot(d_n, grp),
            "knockout_back": boot(kob, grp),
            "copied": boot(copied, grp),
            "patch_half_layer_median": float(np.nanmedian(half)) if np.any(~np.isnan(half)) else None,
            "late_src": {g: boot([x for x, _ in v], [y for _, y in v]) for g, v in src.items()},
            "carrier": dict(carry),
        }
    return out


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m rg5.rq3.fixreport")
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--contexts", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    repo_of = {}
    for ln in a.contexts.open():
        r = json.loads(ln)
        repo_of[r["target_id"]] = r["repo"]
    data = load(a.root, repo_of)
    res = {"pooled": summarise([x for v in data.values() for x in v]),
           "pooled_by_cond": summarise([x for v in data.values() for x in v], by_cond=True),
           "per_model": {m: summarise(v) for m, v in data.items()}}  # fmt: skip
    a.out.write_text(json.dumps(res, indent=1))
    for k, e in res["pooled"].items():
        print(k, e["n"], {x: e[x].get("mean") for x in ("flip_under_C", "flip_under_noise",
                                                       "knockout_back", "copied")})  # fmt: skip


if __name__ == "__main__":
    main()
