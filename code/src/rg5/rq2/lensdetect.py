"""RQ2a -> practice: can the lens trajectory flag a wrong token better than the model's own
confidence?

Each analysed token (error or its matched correct control, from rg5.rq2.lens apply rows) is
a detection example, label 1 = error. Feature sets per token:

- conf:        final log-prob of the emitted token (the usual confidence baseline)
- tuned:       tuned-lens trajectory: relative depth of stable top-1, first top-1 and first
               p >= .5 (1.0 when never), and the token's log-prob and log(rank+1) at 25 / 50 /
               75% of depth
- conf+tuned:  both
- conf+logit:  conf plus the same trajectory features read with the logit lens
               (does a faithful lens matter for detection?)

Per model: L2 logistic regression, out-of-fold scores from 5 repository-grouped folds on
the confirmatory split (AUROC, and the AUROC gain over `conf` with a repo-bootstrap CI);
then the model fitted on the whole confirmatory split is scored on the replication split
(transfer). AUROC is also reported per error class on the out-of-fold scores.

Errors and controls are matched 1:1, so this is a balanced discrimination test of whether
the internals carry information beyond confidence, not a deployment precision estimate.

    python -m rg5.rq2.lensdetect --rows runs/rq2/lens_full/test --cases runs/rq1/test/cases.jsonl \
        --rep-rows runs/rq2/lens_full/dev --rep-cases runs/rq1/dev/cases.jsonl \
        --out runs/rq2/lensdetect
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

QUANTILES = (0.25, 0.5, 0.75)
SETS = ("conf", "tuned", "conf+tuned", "conf+logit")


def trajectory(r: dict, lens: str) -> list[float] | None:
    """Trajectory features of one token under one lens (None if the lens is missing)."""
    from rg5.rq2.lens import MEASURES, depth, first_layer

    ranks, lps = r.get(f"{lens}_rank"), r.get(f"{lens}_logprob")
    if ranks is None or lps is None:
        return None
    n = r["n_layers"]
    out = []
    for m in MEASURES:
        f = first_layer(r, lens, m)
        out.append(1.0 if f is None or f == "na" else depth(f, n))
    for q in QUANTILES:
        i = min(n - 1, round(q * (n - 1)))
        out += [float(lps[i]), math.log1p(ranks[i])]
    return out


def features(r: dict, kind: str) -> list[float] | None:
    conf = [float(r["final_logprob"])]
    if kind == "conf":
        return conf
    lens = "logit" if kind == "conf+logit" else "tuned"
    t = trajectory(r, lens)
    if t is None:
        return None
    return t if kind == "tuned" else conf + t


def examples(rows: list[dict], cases: list[dict]) -> list[dict]:
    """Paired error/control tokens with repo and error class (both roles must be present)."""
    pairs: dict = defaultdict(dict)
    for r in rows:
        pairs[r["case"]][r["role"]] = r
    out = []
    for k, v in sorted(pairs.items()):
        if "error" not in v or "control" not in v or k >= len(cases):
            continue
        c = cases[k]
        for role in ("error", "control"):
            out.append({"row": v[role], "y": int(role == "error"), "repo": c["repo"],
                        "case": k, "error_class": c.get("error_class") or "unknown"})  # fmt: skip
    return out


def matrix(ex: list[dict], kind: str):
    import numpy as np

    X = [features(e["row"], kind) for e in ex]
    keep = [i for i, x in enumerate(X) if x is not None]
    return np.array([X[i] for i in keep], float), keep


def boot_auroc_gain(y, s_new, s_base, groups, n_boot: int = 1000, seed: int = 0) -> dict:
    """AUROC(new) - AUROC(base) on the same examples, repo-cluster bootstrap CI."""
    import numpy as np

    from rg5.rq1.early import auroc

    y, g = np.asarray(y), np.asarray(groups)
    reps = sorted(set(g))
    idx = {r: np.where(g == r)[0] for r in reps}
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        ii = np.concatenate([idx[r] for r in rng.choice(reps, len(reps))])
        d = auroc(y[ii], s_new[ii]) - auroc(y[ii], s_base[ii])
        if not math.isnan(d):
            diffs.append(d)
    est = auroc(y, s_new) - auroc(y, s_base)
    return {"gain": round(est, 4), "ci95": [round(float(np.quantile(diffs, 0.025)), 4),
                                            round(float(np.quantile(diffs, 0.975)), 4)]}  # fmt: skip


def oof_scores(ex: list[dict], kind: str, k: int = 5, seed: int = 0):
    """Out-of-fold scores with repository-grouped folds (NaN where features are missing)."""
    import numpy as np

    from rg5.rq1.early import fit_predict, group_folds

    X, keep = matrix(ex, kind)
    y = np.array([ex[i]["y"] for i in keep])
    g = [ex[i]["repo"] for i in keep]
    s = np.full(len(ex), np.nan)
    for tr, te in group_folds(g, k, seed):
        s[np.array(keep)[te]] = fit_predict(X[tr], y[tr], X[te])
    return s


def evaluate(ex: list[dict], rep: list[dict] | None, n_boot: int = 1000) -> dict:
    import numpy as np

    from rg5.rq1.early import auroc, fit_predict

    y = np.array([e["y"] for e in ex])
    g = [e["repo"] for e in ex]
    scores = {kind: oof_scores(ex, kind) for kind in SETS}
    ok = np.all([~np.isnan(scores[kd]) for kd in SETS], axis=0)  # same examples for all sets
    res = {"n_pairs": int(ok.sum() // 2), "repos": len({g[i] for i in np.where(ok)[0]}),
           "auroc": {kd: round(auroc(y[ok], scores[kd][ok]), 4) for kd in SETS}}  # fmt: skip
    gg = np.asarray(g)[ok]
    res["gain_over_conf"] = {kd: boot_auroc_gain(y[ok], scores[kd][ok], scores["conf"][ok], gg, n_boot)
                             for kd in SETS if kd != "conf"}  # fmt: skip
    res["tuned_vs_logit"] = boot_auroc_gain(y[ok], scores["conf+tuned"][ok],
                                            scores["conf+logit"][ok], gg, n_boot)  # fmt: skip
    by = defaultdict(list)
    for i in np.where(ok)[0]:
        by[ex[i]["error_class"]].append(i)
    res["by_error_class"] = {
        c: {"n_pairs": len(ii) // 2, **{kd: round(auroc(y[ii], scores[kd][ii]), 4) for kd in SETS}}
        for c, ii in sorted(by.items()) if len(ii) >= 40
    }  # fmt: skip
    if rep:
        yr = np.array([e["y"] for e in rep])
        tr = {}
        for kd in SETS:
            X, keep = matrix(ex, kd)
            Xr, keep_r = matrix(rep, kd)
            s = np.full(len(rep), np.nan)
            s[keep_r] = fit_predict(X, y[keep], Xr)
            tr[kd] = s
        okr = np.all([~np.isnan(tr[kd]) for kd in SETS], axis=0)
        gr = np.asarray([e["repo"] for e in rep])[okr]
        res["transfer"] = {"n_pairs": int(okr.sum() // 2),
                           "auroc": {kd: round(auroc(yr[okr], tr[kd][okr]), 4) for kd in SETS},
                           "gain_over_conf": {kd: boot_auroc_gain(yr[okr], tr[kd][okr], tr["conf"][okr], gr, n_boot)
                                              for kd in SETS if kd != "conf"}}  # fmt: skip
    return res


def _cases(path: Path) -> dict[str, list[dict]]:
    by = defaultdict(list)
    for ln in path.open():
        if ln.strip():
            c = json.loads(ln)
            by[c["model"]].append(c)
    return by


def summarise(out: dict) -> str:
    md = ["# Lens trajectory as an error flag (error vs matched correct token)", "",
          ("Out-of-fold AUROC, repository-grouped 5-fold CV on the confirmatory split; "
           "transfer = fitted on it, scored on the replication split. Gain = AUROC minus the "
           "confidence-only AUROC, repo-bootstrap 95% CI."), "",
          "| model | pairs | conf | tuned | conf+tuned | gain [CI] | conf+logit | tuned vs logit [CI] | transfer conf | transfer conf+tuned | transfer gain [CI] |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for m, r in out.items():
        a, gn = r["auroc"], r["gain_over_conf"]["conf+tuned"]
        tl = r["tuned_vs_logit"]
        t = r.get("transfer", {})
        ta, tg = t.get("auroc", {}), t.get("gain_over_conf", {}).get("conf+tuned")
        md.append(f"| {m} | {r['n_pairs']} | {a['conf']:.3f} | {a['tuned']:.3f} | {a['conf+tuned']:.3f} | "
                  f"{gn['gain']:+.3f} [{gn['ci95'][0]:+.3f}, {gn['ci95'][1]:+.3f}] | {a['conf+logit']:.3f} | "
                  f"{tl['gain']:+.3f} [{tl['ci95'][0]:+.3f}, {tl['ci95'][1]:+.3f}] | "
                  f"{ta.get('conf', float('nan')):.3f} | {ta.get('conf+tuned', float('nan')):.3f} | "
                  + (f"{tg['gain']:+.3f} [{tg['ci95'][0]:+.3f}, {tg['ci95'][1]:+.3f}] |" if tg else " |"))  # fmt: skip
    md += ["", "## By error class (out-of-fold AUROC: conf / conf+tuned)", ""]
    for m, r in out.items():
        parts = [f"{c} (n={v['n_pairs']}) {v['conf']:.3f} / {v['conf+tuned']:.3f}"
                 for c, v in r["by_error_class"].items()]  # fmt: skip
        md.append(f"- {m}: " + "; ".join(parts))
    return "\n".join(md) + "\n"


def main(argv: list[str] | None = None) -> None:
    from rg5.rq2.report import _rows

    p = argparse.ArgumentParser(prog="python -m rg5.rq2.lensdetect")
    p.add_argument("--rows", type=Path, required=True, help="lens apply dir, confirmatory split")
    p.add_argument("--cases", type=Path, required=True)
    p.add_argument("--rep-rows", type=Path, help="lens apply dir, replication split")
    p.add_argument("--rep-cases", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--n-boot", type=int, default=1000)
    args = p.parse_args(argv)

    cases = _cases(args.cases)
    rep_rows = _rows(args.rep_rows) if args.rep_rows else {}
    rep_cases = _cases(args.rep_cases) if args.rep_cases else {}
    out = {}
    for model, rows in _rows(args.rows).items():
        ex = examples(rows, cases.get(model, []))
        rep = examples(rep_rows[model], rep_cases.get(model, [])) if model in rep_rows else None
        out[model] = evaluate(ex, rep, args.n_boot)
        print(model, json.dumps(out[model]["auroc"]), flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "lensdetect.json").write_text(json.dumps(out, indent=1))
    md = summarise(out)
    (args.out / "lensdetect.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
