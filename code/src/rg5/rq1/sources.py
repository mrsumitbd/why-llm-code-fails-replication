"""RQ2b (2026-11-12): does a wrong name come from the context or from the model's memory?

For token-track wrong names and their matched controls, sum the direct logit attribution
of attention (reads the prompt) and of MLPs (recalls from the weights) over the last third
of the layers, and flag whether the token's identifier appears in the prompt. Because
controls are mostly names that are in the prompt and errors mostly are not, the paired
error - control difference mixes "error" with "in prompt". This module therefore fits,
over all models pooled, a mixed model per metric

    y ~ error * in_prompt + C(model) + (1 | repo)

and reports the error effect separately for names in and not in the prompt.

    python -m rg5.rq1.sources --replay pilot/rq1/replay --cases pilot/rq1/cases.jsonl \
        --gens pilot/generations --out pilot/rq1/rq2
"""

from __future__ import annotations

import argparse
import gzip
import json
import warnings
from pathlib import Path

from rg5.rq1.locate import in_prompt
from rg5.rq1.stats import pairs

METRICS = ("final_logprob", "first_top1_frac", "attn_late", "mlp_late")


def name_pairs(replay_dir: Path, cases_path: Path, gens: dict) -> list[dict]:
    """One row per token (error or control) of every token-track wrong-name pair."""
    cases_all = [json.loads(ln) for ln in cases_path.open()]
    out = []
    for f in sorted(replay_dir.glob("*.jsonl*")):
        model = f.name.split(".jsonl")[0]
        op = gzip.open if f.suffix == ".gz" else open
        with op(f, "rt") as fh:
            rows = [json.loads(ln) for ln in fh]
        cases = [c for c in cases_all if c["model"] == model]
        for p in pairs(rows, cases):
            if p["track"] != "token" or p["error_class"] != "name":
                continue
            for role in ("error", "control"):
                r = p[role]
                n_layers = len(r["dla_attn"])
                lo = n_layers * 2 // 3
                g = gens[r["gen_key"]]
                first = r["first_top1_layer"]
                out.append({
                    "model": model, "case": p["case"], "error": int(role == "error"),
                    "in_prompt": int(in_prompt(r["token_text"], g["prompt"])),
                    "repo": g["repo"], "final_logprob": r["final_logprob"],
                    "first_top1_frac": (n_layers if first is None else first) / n_layers,
                    "attn_late": sum(r["dla_attn"][lo:]), "mlp_late": sum(r["dla_mlp"][lo:]),
                })  # fmt: skip
    return out


def fit(rows: list[dict]) -> list[dict]:
    import numpy as np
    import pandas as pd
    import statsmodels.formula.api as smf
    from scipy.stats import norm

    df = pd.DataFrame(rows)
    res = []
    for y in METRICS:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            f = smf.mixedlm(f"{y} ~ error * in_prompt + C(model)", df, groups="repo").fit()
        names = list(f.params.index)
        cov = f.cov_params().loc[names, names].values
        for label, terms in (("not_in_prompt", ["error"]), ("in_prompt", ["error", "error:in_prompt"])):  # fmt: skip
            v = np.array([1.0 if n in terms else 0.0 for n in names])
            est, se = float(v @ f.params.values), float(np.sqrt(v @ cov @ v))
            res.append({"metric": y, "names": label, "error_effect": est, "se": se,
                        "p": float(2 * norm.sf(abs(est / se)))})  # fmt: skip
        res.append({"metric": y, "names": "interaction", "error_effect": float(f.params["error:in_prompt"]),
                    "p": float(f.pvalues["error:in_prompt"]),
                    "in_prompt_main": float(f.params["in_prompt"])})  # fmt: skip
    return res


def main(argv: list[str] | None = None) -> None:
    from rg5.rq1.locate import load_gens

    p = argparse.ArgumentParser(prog="python -m rg5.rq1.sources")
    p.add_argument("--replay", type=Path, required=True)
    p.add_argument("--cases", type=Path, required=True)
    p.add_argument("--gens", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("runs/rq1/rq2"))
    args = p.parse_args(argv)
    rows = name_pairs(args.replay, args.cases, load_gens(args.gens))
    res = fit(rows)
    args.out.mkdir(parents=True, exist_ok=True)
    counts = {}
    for r in rows:
        k = f"{'error' if r['error'] else 'control'}_{'in' if r['in_prompt'] else 'not_in'}_prompt"
        counts[k] = counts.get(k, 0) + 1
    (args.out / "sources.json").write_text(json.dumps({"counts": counts, "effects": res}, indent=1))
    print(json.dumps(counts))
    for r in res:
        print(f"{r['metric']:16s} {r['names']:14s} {r['error_effect']:+.3f}  p={r['p']:.2g}")


if __name__ == "__main__":
    main()
