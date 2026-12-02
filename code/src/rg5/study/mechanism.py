"""RQ1 (mechanistic failure taxonomy, agreed with Sumit 2026-11-15): what happens inside the
model at the token where a generation goes wrong, compared with a matched control token of a
passing generation, and how those mechanisms map onto the behavioural outcome categories.

Input: the replay of every located case (rg5.rq1.replay: logit lens and direct logit
attribution of attention and MLP outputs per layer, at the error token and at its control),
the cases themselves (rg5.rq1.locate) and the behavioural outcomes (rg5.study.rq1).

Measures per analysed token (error or control):
- source: whether the token's identifier occurs in the prompt (`in_prompt`: available to copy)
  and which component writes it in the last third of the layers (`attn_late`, `mlp_late`:
  summed direct logit attribution; attention reads the context, MLPs recall from weights);
- commitment: `first_top1_frac`, the relative depth from which the token is and stays the
  logit-lens top-1 (1.0 = never before the output), and `final_logprob`.

Analyses (test split confirmatory; dev reported separately):
1. error vs control per behavioural category: mixed model per measure,
   y ~ error * in_prompt + C(model) + (1 | repo), error effect reported separately for names
   in and not in the prompt (controls are matched on in-prompt status, the model adjusts for
   what matching missed); Benjamini-Hochberg across measures x categories x in-prompt.
2. mechanism classes for every error token, from the source and commitment measures:
     copy_wrong        in prompt, attention writes it          (copied the wrong thing)
     recall_over_ctx   in prompt, MLPs write it                (prior overrides context)
     recall_absent     not in prompt, MLPs write it            (nothing to copy: invented)
     compose_absent    not in prompt, attention writes it      (assembled from context parts)
   crossed with commitment late/early (later than the model's control 75th percentile) and
   confident/unsure (final probability >= 0.5). The class mix of errors is compared with the
   class mix of controls (mixed logistic per class, error fixed effect, repo random effect).
3. shared failures: targets where several models fail with a located token, whether they
   fail at the same token and through the same source class (Fleiss' kappa).

4. attention readout (optional, --attn from rg5.rq1.attend): late-layer attention mass on
   earlier occurrences of the emitted identifier (`attn_emitted_mean` over heads and layers,
   `attn_emitted_max` over heads) and on the prompt (`attn_prompt_mean`) enter analysis 1
   as further measures. For wrong-name errors whose correct name is in the prompt, attention
   on the correct name is compared with attention on the emitted (wrong) name in the same
   token, and with the attention a control pays to its own (correct) name: did the model
   look at the right name and override it, or never look at it?

Sensitivity: everything again on tokens whose replay reproduces the generated token.

    python -m rg5.study.mechanism --replay runs/rq1/test/replay --cases runs/rq1/test/cases.jsonl \
        --gens runs/study/generations --outcomes runs/rq1/test/outcomes.csv --out runs/rq1/test/mech
"""

from __future__ import annotations

import argparse
import gzip
import json
import warnings
from collections import Counter, defaultdict
from pathlib import Path

MEASURES = ("final_logprob", "first_top1_frac", "attn_late", "mlp_late")
ATTN_MEASURES = ("attn_emitted_mean", "attn_emitted_max", "attn_prompt_mean")
SOURCE = ("copy_wrong", "recall_over_ctx", "recall_absent", "compose_absent")


def _read(path: Path) -> list[dict]:
    op = gzip.open if path.suffix == ".gz" else open
    with op(path, "rt") as f:
        return [json.loads(ln) for ln in f if ln.strip()]


def attn_rows(attn_dir: Path) -> dict:
    """(model, case index, role) -> attention-readout measures (rg5.rq1.attend output)."""
    import numpy as np

    out = {}
    for f in sorted(attn_dir.glob("*.jsonl*")):
        model = f.name.split(".jsonl")[0]
        for r in _read(f):
            em = np.asarray(r["mass_emitted"], dtype=float)
            co = None if r.get("mass_correct") is None else np.asarray(r["mass_correct"], float)
            out[(model, r["case"], r["role"])] = {
                "attn_emitted_mean": float(em.mean()), "attn_emitted_max": float(em.max()),
                "attn_prompt_mean": float(np.asarray(r["mass_prompt"], float).mean()),
                "attn_correct_mean": float("nan") if co is None else float(co.mean()),
                "attn_correct_max": float("nan") if co is None else float(co.max()),
                "n_emitted_pos": r["n_emitted_pos"], "correct_name": r.get("correct"),
                "recompute_flag": bool(r.get("recompute_flag", False)),
            }  # fmt: skip
    return out


def correct_vs_emitted(d) -> dict:
    """Wrong-name errors with the correct name in the prompt: attention on the correct vs
    the emitted name (same token), and vs a control's attention on its own (correct) name.
    Differences are tested with repo-clustered OLS (model fixed effects)."""
    import pandas as pd
    import statsmodels.formula.api as smf

    out = {}
    e = d[(d.error == 1) & d.attn_correct_mean.notna()].copy()
    if len(e) < 20:
        return {"n": len(e)}
    out["n"] = len(e)
    for stat in ("mean", "max"):
        e["diff"] = e[f"attn_correct_{stat}"] - e[f"attn_emitted_{stat}"]
        f = smf.ols("diff ~ 1 + C(model)", e).fit(cov_type="cluster",
                                                   cov_kwds={"groups": e.repo.astype("category").cat.codes})  # fmt: skip
        out[f"correct_minus_emitted_{stat}"] = {
            "mean_diff": float(e["diff"].mean()), "share_correct_gt_emitted":
            float((e["diff"] > 0).mean()), "p_intercept": float(f.pvalues["Intercept"])}  # fmt: skip
        ctl = d[(d.error == 0) & (d.case.isin(e.case)) & (d.in_prompt == 1)]
        both = (e[["case", "model", "repo", f"attn_correct_{stat}"]]
                .rename(columns={f"attn_correct_{stat}": "y"}).assign(error=1))  # fmt: skip
        own = (ctl[["case", "model", "repo", f"attn_emitted_{stat}"]]
               .rename(columns={f"attn_emitted_{stat}": "y"}).assign(error=0))  # fmt: skip
        both = pd.concat([both, own], ignore_index=True)
        if both.error.nunique() == 2 and (both.error == 0).sum() >= 10:
            g = smf.ols("y ~ error + C(model)", both).fit(
                cov_type="cluster", cov_kwds={"groups": both.repo.astype("category").cat.codes}
            )
            out[f"error_correct_vs_control_own_{stat}"] = {
                "error_mean": float(both[both.error == 1].y.mean()),
                "control_mean": float(both[both.error == 0].y.mean()),
                "n_controls": int((both.error == 0).sum()),
                "effect": float(g.params["error"]), "p": float(g.pvalues["error"])}  # fmt: skip
    return out


def token_rows(replay_dir: Path, cases: list[dict], gens: dict, outcomes: dict) -> list[dict]:
    """One row per analysed token, with its case's behavioural outcome and the measures."""
    from rg5.rq1.locate import _all_prompts, in_prompt

    by_model: dict[str, list[dict]] = defaultdict(list)
    for c in cases:
        by_model[c["model"]].append(c)
    out = []
    for f in sorted(replay_dir.glob("*.jsonl*")):
        model = f.name.split(".jsonl")[0]
        mcases = by_model.get(model, [])
        for r in _read(f):
            c = mcases[r["case"]]  # replay numbers cases within the model, in file order
            g = gens[r["gen_key"]]
            prompt = (g.get("prompt", "") if r.get("part") is None
                      else g["parts"][r["part"]].get("prompt", "")) or _all_prompts(g)  # fmt: skip
            n = len(r["dla_attn"])
            lo = n * 2 // 3
            first = r["first_top1_layer"]
            out.append({
                "model": model, "case": f"{model}:{r['case']}", "role": r["role"],
                "error": int(r["role"] == "error"), "repo": c["repo"],
                "target_id": c["target_id"], "track": c.get("track", "token"),
                "error_class": c.get("error_class"), "exception": c.get("exception"),
                "outcome": outcomes.get((model, c["target_id"]), "unknown"),
                "token_text": r["token_text"], "in_prompt": int(in_prompt(r["token_text"], prompt)),
                "final_logprob": r["final_logprob"],
                "first_top1_frac": (n if first is None else first) / n,
                "attn_late": sum(r["dla_attn"][lo:]), "mlp_late": sum(r["dla_mlp"][lo:]),
                "replay_agrees": bool(r["replay_agrees"]),
            })  # fmt: skip
    return out


def source_class(row: dict) -> str:
    attn = row["attn_late"] >= row["mlp_late"]
    if row["in_prompt"]:
        return "copy_wrong" if attn else "recall_over_ctx"
    return "compose_absent" if attn else "recall_absent"


def bh(ps: list[float]) -> list[float]:
    n = len(ps)
    order = sorted(range(n), key=lambda i: ps[i], reverse=True)
    q, run = [0.0] * n, 1.0
    for k, i in enumerate(order):
        run = min(run, ps[i] * n / (n - k))
        q[i] = run
    return q


def error_effects(df, adjust_confidence: bool = False, measures=None, outcomes=None) -> list[dict]:
    """Analysis 1: per outcome category, error vs control on every measure.

    With ``adjust_confidence`` each internal measure is compared at equal final
    confidence (B-spline in final_logprob), asking whether the error's internal
    signature goes beyond what any equally uncertain token looks like. Confidence is
    partly downstream of the measures, so this is a conservative lower bound."""
    import numpy as np
    import pandas as pd
    import statsmodels.formula.api as smf
    from scipy.stats import norm

    res = []
    for cat, d0 in df.groupby("outcome"):
        if outcomes is not None and cat not in outcomes:
            continue
        if d0.case.nunique() < 30 or d0.error.nunique() < 2:
            continue
        for y in [m for m in (measures or MEASURES + ATTN_MEASURES)
                  if m in d0 and d0[m].notna().sum() > 30]:  # fmt: skip
            if adjust_confidence and y == "final_logprob":
                continue
            # attention measures are missing for some tokens (model not run, sequence
            # skipped): keep complete error/control pairs, as floats (patsy needs numbers)
            d = d0.assign(**{y: pd.to_numeric(d0[y], errors="coerce")}).dropna(subset=[y])
            both = d.groupby("case").role.nunique()
            d = d[d.case.isin(both[both == 2].index)]
            if d.case.nunique() < 30:
                continue
            conf = " + bs(final_logprob, df=4)" if adjust_confidence else ""
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    f = smf.mixedlm(f"{y} ~ error * in_prompt + C(model){conf}", d,
                                    groups="repo").fit()  # fmt: skip
            except Exception as e:  # noqa: BLE001 - singular designs in small categories
                res.append(
                    {"outcome": cat, "measure": y, "error": f"{type(e).__name__}: {e}"[:300]}
                )
                continue
            names = list(f.params.index)
            cov = f.cov_params().loc[names, names].values
            for label, terms in (("not_in_prompt", ["error"]),
                                 ("in_prompt", ["error", "error:in_prompt"])):  # fmt: skip
                if "error:in_prompt" not in names and label == "in_prompt":
                    continue
                v = np.array([1.0 if n in terms else 0.0 for n in names])
                est, se = float(v @ f.params.values), float(np.sqrt(v @ cov @ v))
                res.append({"outcome": cat, "measure": y, "names": label,
                            "n_cases": int(d.case.nunique()), "effect": est, "se": se,
                            "p": float(2 * norm.sf(abs(est / se)))})  # fmt: skip
    ok = [r for r in res if "p" in r]
    for r, q in zip(ok, bh([r["p"] for r in ok])):
        r["q"] = q
    return res


def classes(df):
    """Analysis 2: source x commitment class per token; late = beyond the model's control
    75th percentile of first_top1_frac."""
    d = df.copy()
    d["source"] = d.apply(source_class, axis=1)
    p75 = d[d.error == 0].groupby("model").first_top1_frac.quantile(0.75)
    d["late"] = d.apply(lambda r: r.first_top1_frac > p75.get(r.model, 1.0), axis=1)
    d["confident"] = d.final_logprob >= -0.6931  # p >= 0.5
    return d


def class_contrasts(d) -> list[dict]:
    """Is a source class more common among errors than among their controls?"""
    import statsmodels.api as sm
    import statsmodels.formula.api as smf

    res = []
    for cls in SOURCE:
        y = (d.source == cls).astype(int)
        if y.sum() < 20:
            continue
        dd = d.assign(y=y).sort_values("repo")
        try:
            f = smf.gee("y ~ error + C(model)", "repo", dd, family=sm.families.Binomial(),
                        cov_struct=sm.cov_struct.Exchangeable()).fit()  # fmt: skip
            import math

            res.append({"class": cls, "share_error": float(dd[dd.error == 1].y.mean()),
                        "share_control": float(dd[dd.error == 0].y.mean()),
                        "or": math.exp(f.params["error"]),
                        "or_ci95": [math.exp(x) for x in f.conf_int().loc["error"]],
                        "p": float(f.pvalues["error"])})  # fmt: skip
        except Exception as e:  # noqa: BLE001
            res.append({"class": cls, "error": type(e).__name__})
    ok = [r for r in res if "p" in r]
    for r, q in zip(ok, bh([r["p"] for r in ok])):
        r["q"] = q
    return res


def fleiss_kappa(table: list[list[int]]) -> float:
    """table[i][j] = raters putting subject i in category j (equal raters per subject)."""
    import numpy as np

    t = np.asarray(table, dtype=float)
    n = t.sum(1)[0]
    p_j = t.sum(0) / t.sum()
    P_i = ((t * t).sum(1) - n) / (n * (n - 1))
    Pe = (p_j**2).sum()
    return float((P_i.mean() - Pe) / (1 - Pe)) if Pe < 1 else float("nan")


def krippendorff_alpha_nominal(units: list[list[str]]) -> float:
    """Krippendorff's alpha for nominal values. units[u] holds the values the coders gave unit u;
    coders may differ per unit (missing ratings), units with fewer than two values are ignored."""
    import numpy as np

    units = [u for u in units if len(u) >= 2]
    cats = sorted({v for u in units for v in u})
    idx = {c: i for i, c in enumerate(cats)}
    o = np.zeros((len(cats), len(cats)))
    for u in units:
        cnt = np.zeros(len(cats))
        for v in u:
            cnt[idx[v]] += 1
        o += (np.outer(cnt, cnt) - np.diag(cnt)) / (len(u) - 1)
    n_c = o.sum(1)
    n = n_c.sum()
    if n <= 1:
        return float("nan")
    d_o = o.sum() - np.trace(o)
    d_e = (n_c.sum() ** 2 - (n_c**2).sum()) / (n - 1)
    return float(1 - d_o / d_e) if d_e > 0 else float("nan")


def agreement_alpha(d, min_models: int = 2, n_boot: int = 2000, seed: int = 0) -> dict:
    """Cross-model agreement on the source class of the located failing token, per target
    (unit = target, coder = model, value = source class), as Krippendorff's alpha, which allows
    a different number of models per target. 95% CI from a bootstrap over repositories."""
    import numpy as np

    e = d[(d.error == 1) & (d.track == "token")].drop_duplicates(["target_id", "model"])
    per = {t: (g.repo.iloc[0], list(g.source)) for t, g in e.groupby("target_id")}
    per = {t: v for t, v in per.items() if len(v[1]) >= min_models}
    by_repo = defaultdict(list)
    for _t, (repo, vals) in per.items():
        by_repo[repo].append(vals)
    repos = sorted(by_repo)
    alpha = krippendorff_alpha_nominal([v for r in repos for v in by_repo[r]])
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        pick = rng.choice(len(repos), len(repos), replace=True)
        boots.append(krippendorff_alpha_nominal([v for i in pick for v in by_repo[repos[i]]]))
    lo, hi = np.nanpercentile(boots, [2.5, 97.5])
    return {"alpha": alpha, "ci": [float(lo), float(hi)], "targets": len(per), "repos": len(repos),
            "ratings": int(sum(len(v[1]) for v in per.values())), "min_models": min_models}


def shared(d, min_models: int = 3) -> dict:
    """Analysis 3: targets where at least `min_models` models fail with a token-track case."""
    e = d[(d.error == 1) & (d.track == "token")]
    per = e.groupby("target_id")
    rows, same_tok = [], 0
    for _tid, g in per:
        g = g.drop_duplicates("model")
        if len(g) < min_models:
            continue
        rows.append(g)
        if g.token_text.str.strip().nunique() == 1:
            same_tok += 1
    out = {"targets": len(rows), "same_token_all_models": same_tok}
    by_k = defaultdict(list)
    for g in rows:
        by_k[len(g)].append([int((g.source == c).sum()) for c in SOURCE])
    out["fleiss_kappa_source"] = {k: fleiss_kappa(v) for k, v in by_k.items() if len(v) >= 10}
    out["targets_by_models"] = {k: len(v) for k, v in by_k.items()}
    # Krippendorff's alpha handles a varying number of models per target in one value; the
    # paper reports it (with a repository-bootstrap CI) instead of Fleiss' kappa per k.
    out["krippendorff_alpha_source"] = {
        f"min{k}": agreement_alpha(d, min_models=k) for k in (2, min_models)
    }
    return out


def summarise(d, effects, contrasts, sh, adjusted=(), split: str = "test") -> str:
    e = d[d.error == 1]
    md = [f"# RQ1 mechanisms ({split})", "",
          (f"{e.case.nunique()} error tokens with controls; replay reproduces "
           f"{100 * d.replay_agrees.mean():.1f}% of analysed tokens."), "",
          "## Source class of error tokens by behavioural outcome (% of row)", "",
          "| outcome | n | " + " | ".join(SOURCE) + " | late | unsure |",
          "|---|---|" + "---|" * (len(SOURCE) + 2)]  # fmt: skip
    for cat, g in e.groupby("outcome"):
        c = Counter(g.source)
        md.append(f"| {cat} | {len(g)} | " + " | ".join(f"{100 * c[s] / len(g):.0f}" for s in SOURCE)
                  + f" | {100 * g.late.mean():.0f} | {100 * (~g.confident).mean():.0f} |")  # fmt: skip
    ctl = d[d.error == 0]
    c = Counter(ctl.source)
    md.append(f"| (controls) | {len(ctl)} | " + " | ".join(f"{100 * c[s] / len(ctl):.0f}" for s in SOURCE)
              + f" | {100 * ctl.late.mean():.0f} | {100 * (~ctl.confident).mean():.0f} |")  # fmt: skip
    md += ["", "## Source classes: errors vs controls (GEE, BH)", ""]
    for r in contrasts:
        if "p" in r:
            md.append(f"- {r['class']}: errors {100 * r['share_error']:.0f}% vs controls "
                      f"{100 * r['share_control']:.0f}%, OR {r['or']:.2f}, q={r['q']:.3g}")  # fmt: skip
    md += ["", "## Error vs control per outcome and measure (mixed model, BH q < .05)", ""]
    for r in effects:
        if r.get("q", 1) < 0.05:
            md.append(f"- {r['outcome']} / {r['measure']} / {r['names']}: "
                      f"{r['effect']:+.3f} (se {r['se']:.3f}, n={r['n_cases']}), q={r['q']:.3g}")  # fmt: skip
    md += ["", "## Same, at equal confidence (spline in final_logprob; BH q < .05)", ""]
    for r in adjusted:
        if r.get("q", 1) < 0.05:
            md.append(f"- {r['outcome']} / {r['measure']} / {r['names']}: "
                      f"{r['effect']:+.3f} (se {r['se']:.3f}, n={r['n_cases']}), q={r['q']:.3g}")  # fmt: skip
    md += ["", f"## Shared failures: {json.dumps(sh)}", ""]
    return "\n".join(md)


def main(argv: list[str] | None = None) -> None:
    import pandas as pd

    from rg5.rq1.locate import load_gens

    p = argparse.ArgumentParser(prog="python -m rg5.study.mechanism")
    p.add_argument("--replay", type=Path, required=True)
    p.add_argument("--cases", type=Path, required=True)
    p.add_argument("--gens", type=Path, required=True)
    p.add_argument("--outcomes", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--split", default="test")
    p.add_argument("--attn", type=Path, help="rg5.rq1.attend output dir (optional)")
    args = p.parse_args(argv)

    oc = pd.read_csv(args.outcomes)
    outcomes = {(m, t): o for m, t, o in zip(oc.model, oc.target_id, oc.outcome)}
    rows = token_rows(args.replay, _read(args.cases), load_gens(args.gens), outcomes)
    df = pd.DataFrame(rows)
    if args.attn:
        at = attn_rows(args.attn)
        idx = [(r["model"], int(r["case"].split(":")[-1]), r["role"]) for r in rows]
        extra = pd.DataFrame([at.get(k, {}) for k in idx], index=df.index)
        df = pd.concat([df, extra], axis=1)
        for c in (*ATTN_MEASURES, "attn_correct_mean", "attn_correct_max"):
            df[c] = pd.to_numeric(df.get(c), errors="coerce")
        flag = df.get("recompute_flag").fillna(False).astype(bool)
        df["recompute_flag"] = flag
    d = classes(df)
    args.out.mkdir(parents=True, exist_ok=True)
    d.to_csv(args.out / "tokens.csv", index=False)
    result = {}
    for label, dd in (("all", d), ("replay_agrees", d[d.replay_agrees])):
        # keep only cases whose error and control both survive the filter
        keep = dd.groupby("case").role.nunique()
        dd = dd[dd.case.isin(keep[keep == 2].index)]
        if "attn_correct_mean" in dd:
            result.setdefault("attention", {})[label] = correct_vs_emitted(dd)
            if "recompute_flag" in dd:
                ok = dd[~dd.recompute_flag]
                result["attention"][label + "_recompute_ok"] = correct_vs_emitted(ok)
        result[label] = {"effects": error_effects(dd),
                         "effects_conf_adjusted": error_effects(dd, adjust_confidence=True),
                         "class_contrasts": class_contrasts(dd), "shared": shared(dd)}  # fmt: skip
    (args.out / "mechanism.json").write_text(json.dumps(result, indent=1, default=float))
    md = summarise(d, result["all"]["effects"], result["all"]["class_contrasts"],
                   result["all"]["shared"], result["all"]["effects_conf_adjusted"], args.split)  # fmt: skip
    if "attention" in result:
        md += "\n## Attention on the correct vs the emitted name\n\n```\n"
        md += json.dumps(result["attention"], indent=1, default=float) + "\n```\n"
    (args.out / "mechanism.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
