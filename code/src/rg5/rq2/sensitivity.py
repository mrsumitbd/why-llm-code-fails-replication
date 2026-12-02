"""RQ2 sensitivity: headline numbers without targets flagged as memorised (rg5 RQ5 scan:
original code shares a >= 50-token span with The Stack, study/memorised_targets.csv).

For every mean-type headline quantity this reports the estimate on all units, on the units
whose target is not flagged, and the difference (all - kept) with a joint repository
bootstrap: each replicate resamples repositories once and recomputes both means, so the CI
reflects how much the flagged targets move the estimate. Sections (each skipped when its
input is not given):

- lens:       error - control relative settle depth per model, tuned and logit lens, three
              measures (rg5.rq2.lens apply rows + rq1 cases of the split)
- attention:  delta - delta_random per model, mode and window (rg5.rq2.attention rows +
              cases_attn.jsonl)
- patching:   per model: share of the effect left after hint knockout per window, mean
              residual recovery per layer and the first layer where the median reaches .5
              (rg5.rq2.patching rows; target via generation key)
- ablate:     dlogp per edit and label per model (rg5.rq2.ablate rows)

`filter` writes copies of row files (jsonl dirs or a tokens.csv) without the flagged
targets, so the switch check, the per-model breakdown and the attribute probe can be rerun
unchanged on them (the probe has its own --exclude-targets option).

    python -m rg5.rq2.sensitivity summary --exclude study/memorised_targets.csv \
        --evals $RG5_WORK/study/evals/testdev.jsonl --split test \
        --lens-rows $RG5_WORK/rq2/lens_full/test --cases $RG5_WORK/rq1/test/cases.jsonl \
        --attn-rows ... --attn-cases ... --patch-rows ... --ablate-rows ... --out out.json
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

N_BOOT = 2000


def load_exclude(path: Path) -> set[str]:
    with path.open() as f:
        return {r["target_id"] for r in csv.DictReader(f)}


def gen_targets(evals: Path | None) -> dict[str, str]:
    out = {}
    if evals is None:
        return out
    for ln in evals.open():
        if ln.strip():
            e = json.loads(ln)
            out[e["gen_key"]] = e["target_id"]
    return out


def drop_diff(values, groups, keep, n_boot: int = N_BOOT, seed: int = 0) -> dict:
    """Mean on all units, on the kept units, and all - kept with a joint repo bootstrap."""
    import numpy as np

    v = np.asarray(values, dtype=float)
    g = np.asarray(groups)
    k = np.asarray(keep, dtype=bool)
    ok = ~np.isnan(v)
    v, g, k = v[ok], g[ok], k[ok]
    if len(v) == 0 or k.sum() == 0:
        return {"n_all": len(v), "n_kept": int(k.sum())}
    reps = sorted(set(g))
    idx = {r: np.where(g == r)[0] for r in reps}
    rng = np.random.default_rng(seed)
    a_b, k_b, d_b = [], [], []
    for _ in range(n_boot):
        ii = np.concatenate([idx[r] for r in rng.choice(reps, len(reps))])
        kk = ii[k[ii]]
        if len(kk) == 0:
            continue
        a, b = v[ii].mean(), v[kk].mean()
        a_b.append(a)
        k_b.append(b)
        d_b.append(a - b)

    def ci(x):
        return [round(float(np.quantile(x, 0.025)), 4), round(float(np.quantile(x, 0.975)), 4)]

    return {"n_all": len(v), "n_kept": int(k.sum()), "n_dropped": int((~k).sum()),
            "all": round(float(v.mean()), 4), "all_ci95": ci(a_b),
            "kept": round(float(v[k].mean()), 4), "kept_ci95": ci(k_b),
            "diff": round(float(v.mean() - v[k].mean()), 4), "diff_ci95": ci(d_b)}  # fmt: skip


def _jsonl(d: Path) -> dict[str, list[dict]]:
    from rg5.rq2.report import _rows

    return _rows(d)


def _cases_by_model(path: Path) -> dict[str, list[dict]]:
    by = defaultdict(list)
    for ln in path.open():
        if ln.strip():
            c = json.loads(ln)
            by[c["model"]].append(c)
    return by


def lens_section(rows_dir: Path, cases_path: Path, excl: set[str], n_boot: int) -> dict:
    from rg5.rq2.lens import MEASURES, depth, first_layer

    cases = _cases_by_model(cases_path)
    out = {}
    for model, rows in _jsonl(rows_dir).items():
        cs = cases.get(model, [])
        pairs: dict = defaultdict(dict)
        for r in rows:
            pairs[r["case"]][r["role"]] = r
        keys = [
            k for k, v in sorted(pairs.items()) if "error" in v and "control" in v and k < len(cs)
        ]
        g = [cs[k]["repo"] for k in keys]
        keep = [cs[k]["target_id"] not in excl for k in keys]
        res = {}
        for lens in ("tuned", "logit"):
            for m in MEASURES:
                vals = []
                for k in keys:
                    fe = first_layer(pairs[k]["error"], lens, m)
                    fc = first_layer(pairs[k]["control"], lens, m)
                    if fe == "na" or fc == "na":
                        vals.append(float("nan"))
                        continue
                    n = pairs[k]["error"]["n_layers"]
                    vals.append(depth(fe, n) - depth(fc, n))
                res[f"{lens}/{m}"] = drop_diff(vals, g, keep, n_boot)
        out[model] = res
    return out


def attention_section(rows_dir: Path, cases_path: Path, excl: set[str], n_boot: int) -> dict:
    cases = [json.loads(ln) for ln in cases_path.open() if ln.strip()]
    out = {}
    for model, rows in _jsonl(rows_dir).items():
        out[model] = {}
        for mode in ("knockout", "steer"):
            rs = [r for r in rows if r["mode"] == mode]
            if not rs:
                continue
            g = [cases[r["case"]].get("repo") or cases[r["case"]]["target_id"] for r in rs]
            keep = [cases[r["case"]]["target_id"] not in excl for r in rs]
            res = {}
            for key in rs[0]["effects"]:
                vals = []
                for r in rs:
                    e = r["effects"][key]
                    dr = e["delta_random"]
                    vals.append(float("nan") if dr is None else e["delta"] - dr)
                res[key] = drop_diff(vals, g, keep, n_boot)
            out[model][mode] = res
    return out


def patching_section(rows_dir: Path, g2t: dict, excl: set[str], n_boot: int) -> dict:
    import numpy as np

    out = {}
    for model, rows in _jsonl(rows_dir).items():
        helped = [r for r in rows if "recovery" in r]
        if not helped:
            continue
        keep = [g2t.get(r["gen_key"]) not in excl for r in helped]
        g = [r.get("repo") or r["gen_key"] for r in helped]
        res = {"n_helped": len(helped), "n_dropped": int(len(helped) - sum(keep))}
        M = np.array([r["recovery"]["resid"] for r in helped], dtype=float)
        kk = np.array(keep)
        for name, sub in (("all", M), ("kept", M[kk])):
            med = np.median(sub, 0)
            res[f"resid_crosses_half_at_{name}"] = next(
                (i for i, x in enumerate(med) if x >= 0.5), None
            )
        res["n_layers"] = int(M.shape[1])
        ko = [i for i, r in enumerate(helped) if "hint_knockout_remaining" in r]
        if ko:
            for w in helped[ko[0]]["hint_knockout_remaining"]:
                res[f"hint_knockout_remaining/{w}"] = drop_diff(
                    [helped[i]["hint_knockout_remaining"][w] for i in ko],
                    [g[i] for i in ko], [keep[i] for i in ko], n_boot)  # fmt: skip
        L = M.shape[1]
        for frac in (0.5, 0.75):
            la = min(L - 1, round(frac * (L - 1)))
            res[f"resid_recovery_at_{frac:g}_depth"] = drop_diff(M[:, la], g, keep, n_boot)
        out[model] = res
    return out


def ablate_section(rows_dir: Path, excl: set[str], n_boot: int, split_of: dict | None = None,
                   split: str | None = None) -> dict:  # fmt: skip
    out = {}
    for model, rows in _jsonl(rows_dir).items():
        if split and split_of:
            rows = [r for r in rows if split_of.get(r["target_id"]) == split]
        out[model] = {}
        for lab, name in ((0, "missing"), (1, "existing")):
            sub = [r for r in rows if (r["label"] == 0) == (lab == 0)]
            if not sub:
                continue
            g = [r["repo"] for r in sub]
            keep = [r["target_id"] not in excl for r in sub]
            out[model][name] = {e: drop_diff([r["effects"][e]["dlogp"] for r in sub], g, keep, n_boot)
                                for e in sub[0]["effects"]}  # fmt: skip
    return out


def summary(args) -> None:
    from rg5.rq2.shared import target_splits

    excl = load_exclude(args.exclude)
    out = {"split": args.split, "excluded_targets": sorted(excl)}
    if args.lens_rows and args.cases:
        out["lens"] = lens_section(args.lens_rows, args.cases, excl, args.n_boot)
    if args.attn_rows and args.attn_cases:
        out["attention"] = attention_section(args.attn_rows, args.attn_cases, excl, args.n_boot)
    if args.patch_rows:
        out["patching"] = patching_section(
            args.patch_rows, gen_targets(args.evals), excl, args.n_boot
        )
    if args.ablate_rows:
        split_of = target_splits(args.targets) if args.targets else None
        out["ablate"] = ablate_section(args.ablate_rows, excl, args.n_boot, split_of, args.split)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1))
    print(render(out))


def render(out: dict) -> str:
    """Markdown lines for every quantity: all -> kept, diff [CI]."""
    lines = [f"# RQ2 without memorised targets ({out['split']})", ""]

    def walk(prefix, d):
        if isinstance(d, dict) and "diff" in d:
            lines.append(f"- {prefix}: {d['all']:+.3f} -> {d['kept']:+.3f} (n {d['n_all']} -> "
                         f"{d['n_kept']}), diff {d['diff']:+.3f} [{d['diff_ci95'][0]:+.3f}, "
                         f"{d['diff_ci95'][1]:+.3f}]")  # fmt: skip
        elif isinstance(d, dict):
            for k, v in d.items():
                walk(f"{prefix}/{k}" if prefix else k, v)
        elif prefix.split("/")[-1].startswith("resid_crosses"):
            lines.append(f"- {prefix}: {d}")

    for sec in ("lens", "attention", "patching", "ablate"):
        if sec in out:
            lines.append(f"## {sec}")
            walk("", out[sec])
            lines.append("")
    return "\n".join(lines)


def filter_rows(args) -> None:
    """Copy row files without the flagged targets (target via target_id, case or gen_key)."""
    excl = load_exclude(args.exclude)
    g2t = gen_targets(args.evals)
    cases = _cases_by_model(args.cases) if args.cases else {}
    args.out.mkdir(parents=True, exist_ok=True)
    if args.src.is_file() and args.src.suffix == ".csv":
        with args.src.open() as f:
            rd = csv.DictReader(f)
            rows = list(rd)
            fields = rd.fieldnames
        kept = [r for r in rows if r["target_id"] not in excl]
        with (args.out / args.src.name).open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(kept)
        print(json.dumps({"file": args.src.name, "rows": len(rows), "kept": len(kept)}))
        return
    for p in sorted(args.src.glob("*.jsonl")):
        model = p.stem
        n = k = 0
        with p.open() as fin, (args.out / p.name).open("w") as fout:
            for ln in fin:
                if not ln.strip():
                    continue
                n += 1
                r = json.loads(ln)
                t = r.get("target_id") or g2t.get(r.get("gen_key"))
                if t is None and "case" in r and model in cases and r["case"] < len(cases[model]):
                    t = cases[model][r["case"]]["target_id"]
                if t in excl:
                    continue
                k += 1
                fout.write(ln if ln.endswith("\n") else ln + "\n")
        print(json.dumps({"file": p.name, "rows": n, "kept": k}))


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m rg5.rq2.sensitivity")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("summary")
    s.add_argument("--exclude", type=Path, required=True, help="csv with a target_id column")
    s.add_argument("--split", default="test")
    s.add_argument("--evals", type=Path, help="evals jsonl (gen_key -> target_id)")
    s.add_argument("--targets", type=Path, nargs="*", help="targets jsonl (target -> split)")
    s.add_argument("--lens-rows", type=Path)
    s.add_argument("--cases", type=Path, help="rq1 cases.jsonl of the split (lens rows)")
    s.add_argument("--attn-rows", type=Path)
    s.add_argument("--attn-cases", type=Path)
    s.add_argument("--patch-rows", type=Path)
    s.add_argument("--ablate-rows", type=Path)
    s.add_argument("--n-boot", type=int, default=N_BOOT)
    s.add_argument("--out", type=Path, required=True)
    f = sub.add_parser("filter")
    f.add_argument("--exclude", type=Path, required=True)
    f.add_argument("--src", type=Path, required=True, help="dir of <model>.jsonl, or a .csv")
    f.add_argument("--evals", type=Path)
    f.add_argument("--cases", type=Path, help="per-model case index (rows keyed by case)")
    f.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)
    {"summary": summary, "filter": filter_rows}[args.cmd](args)


if __name__ == "__main__":
    main()
