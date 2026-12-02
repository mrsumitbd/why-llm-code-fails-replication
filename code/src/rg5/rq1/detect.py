"""RQ2c (2026-11-12): can the model's own confidence pick out wrong names one by one?

stats.py shows that wrong names have lower log-probability than matched correct names on
average. This module asks whether that is usable as a detector:

- AUROC of -logprob for wrong-name tokens vs their matched controls, with a 95% interval
  from a bootstrap over repositories;
- at fixed thresholds, the share of wrong names caught vs the share of all tokens flagged in
  generations that pass their tests (the false-alarm cost);
- within its own generation, how often the wrong name is among the 5% / 10% least
  confident tokens.

    python -m rg5.rq1.detect --replay pilot/rq1/replay --cases pilot/rq1/cases.jsonl \
        --gens pilot/generations --evals pilot/evaluations.jsonl.gz --out pilot/rq1/rq2
"""

from __future__ import annotations

import argparse
import gzip
import json
import random
from pathlib import Path

from rg5.rq1.early import auroc
from rg5.rq1.stats import pairs

THRESHOLDS = (-0.1, -0.5, -1.0)


def _rows(path: Path) -> list[dict]:
    op = gzip.open if path.suffix == ".gz" else open
    with op(path, "rt") as f:
        return [json.loads(ln) for ln in f if ln.strip()]


def repo_bootstrap_auroc(e, c, repos, n_boot: int = 1000, seed: int = 0) -> tuple[float, float]:
    import numpy as np

    by_repo: dict[str, list[int]] = {}
    for i, r in enumerate(repos):
        by_repo.setdefault(r, []).append(i)
    keys, rng, vals = sorted(by_repo), random.Random(seed), []
    for _ in range(n_boot):
        ii = [i for k in rng.choices(keys, k=len(keys)) for i in by_repo[k]]
        y = np.r_[np.ones(len(ii)), np.zeros(len(ii))]
        vals.append(auroc(y, -np.r_[e[ii], c[ii]]))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


def analyse(model: str, prs: list[dict], gens: dict, passed: set[str]) -> dict:
    import numpy as np

    e = np.array([p["error"]["final_logprob"] for p in prs])
    c = np.array([p["control"]["final_logprob"] for p in prs])
    y = np.r_[np.ones(len(e)), np.zeros(len(c))]
    lo, hi = repo_bootstrap_auroc(e, c, [p["repo"] for p in prs])
    passing = [g["token_logprobs"] for k, g in gens.items()
               if g["model"] == model and k in passed and g.get("token_logprobs")]  # fmt: skip
    all_lp = np.concatenate([np.asarray(x, float) for x in passing])
    mean_len = float(np.mean([len(x) for x in passing]))
    pct = []
    for p in prs:
        lp = gens[p["error"]["gen_key"]].get("token_logprobs")
        if lp:
            pct.append(float(np.mean(np.asarray(lp, float) < p["error"]["final_logprob"])))
    pct = np.array(pct)
    return {
        "model": model, "n": len(prs), "auroc": auroc(y, -np.r_[e, c]), "auroc_ci": [lo, hi],
        "thresholds": [{"logprob_below": t, "wrong_names_caught": float((e < t).mean()),
                        "passing_tokens_flagged": float((all_lp < t).mean()),
                        "flags_per_passing_generation": float((all_lp < t).mean() * mean_len)}
                       for t in THRESHOLDS],
        "within_generation": {"n": len(pct), "bottom_5pct": float((pct < 0.05).mean()),
                              "bottom_10pct": float((pct < 0.10).mean())},
    }  # fmt: skip


def main(argv: list[str] | None = None) -> None:
    from rg5.rq1.locate import load_gens

    p = argparse.ArgumentParser(prog="python -m rg5.rq1.detect")
    p.add_argument("--replay", type=Path, required=True)
    p.add_argument("--cases", type=Path, required=True)
    p.add_argument("--gens", type=Path, required=True)
    p.add_argument("--evals", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("runs/rq1/rq2"))
    args = p.parse_args(argv)
    gens = load_gens(args.gens)
    passed = {r["gen_key"] for r in _rows(args.evals) if r["outcome"] == "pass"}
    cases_all = _rows(args.cases)
    res = []
    for f in sorted(args.replay.glob("*.jsonl*")):
        model = f.name.split(".jsonl")[0]
        cases = [c for c in cases_all if c["model"] == model]
        prs = [q for q in pairs(_rows(f), cases)
               if q["track"] == "token" and q["error_class"] == "name"]  # fmt: skip
        r = analyse(model, prs, gens, passed)
        res.append(r)
        print(f"{model:20s} n={r['n']:3d} AUROC {r['auroc']:.2f} "
              f"[{r['auroc_ci'][0]:.2f}, {r['auroc_ci'][1]:.2f}]")  # fmt: skip
        for t in r["thresholds"]:
            print(f"   logprob < {t['logprob_below']:+.1f}: catches {100 * t['wrong_names_caught']:.0f}%"
                  f", flags {100 * t['passing_tokens_flagged']:.1f}% of passing tokens"
                  f" ({t['flags_per_passing_generation']:.0f}/generation)")  # fmt: skip
        w = r["within_generation"]
        print(f"   in own generation: bottom 5% {100 * w['bottom_5pct']:.0f}%, "
              f"bottom 10% {100 * w['bottom_10pct']:.0f}%")  # fmt: skip
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "detect.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
