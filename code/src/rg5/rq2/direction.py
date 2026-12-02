"""RQ2c follow-up (2026-11-15, Sumit approved the plan): what is the shared early
"difficulty" signal?

rg5.rq2.shared showed that each model's last-prompt-token state predicts pass/fail mostly
through task difficulty shared by all five models. Three questions, on targets captured
(not truncated) for all five models:

1. Is it the same signal in every model? Out-of-fold probe scores of the five models
   (each trained on its own labels; layer and L2 by inner CV) are correlated pairwise
   (Spearman), and the states at the chosen layers are compared with linear CKA.
2. Does every model encode graded difficulty? A ridge probe per model predicts k_all, the
   number of the five models that pass (0..5); out-of-fold Spearman with k_all.
3. What does it track? Each model's out-of-fold probe score is regressed on interpretable,
   model-independent target properties (granularity, size in lines, number of
   dependencies, share of dependencies visible in the file context, docstring, prompt
   length, number of covering tests). Reported: R^2, standardised coefficients, and
   whether the residual (the part the properties do not explain) still predicts the
   model's own outcome (AUROC, repo bootstrap vs 0.5): that residual is what is
   "inside the model" beyond surface properties. The nested test of the same question:
   stacked features + probe score (inner out-of-fold) vs features alone, repo bootstrap.

    python -m rg5.rq2.direction --out $RG5_WORK/rq1/early_study \
        --targets study/targets_test.jsonl study/targets_dev.jsonl
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from rg5.rq2.shared import MODELS

FEATURES = ("is_class", "log_lines", "n_deps", "deps_in_context", "has_docstring",
            "log_prompt_tokens", "n_tests")  # fmt: skip


def target_features(t: dict, prompt_tokens: int) -> list[float]:
    """Interpretable, model-independent properties of a target (FEATURES order)."""
    import math

    deps = t.get("deps") or []
    ctx = t.get("context") or ""
    seen = sum(bool(re.search(rf"(?<!\w){re.escape(d)}(?!\w)", ctx)) for d in deps)
    return [float(t["granularity"] == "class"), math.log1p(t.get("n_lines") or 0),
            float(len(deps)), seen / len(deps) if deps else 1.0, float(bool(t.get("has_docstring"))),
            math.log1p(prompt_tokens), float(len(t.get("covering_tests") or []))]  # fmt: skip


def linear_cka(X, Y) -> float:
    """Linear CKA between two [n, d] representations of the same n examples."""
    import numpy as np

    X = X - X.mean(0)
    Y = Y - Y.mean(0)
    Kx, Ky = X @ X.T, Y @ Y.T
    hsic = (Kx * Ky).sum()
    return float(hsic / np.sqrt((Kx * Kx).sum() * (Ky * Ky).sum()))


def ridge_oof(X, y, folds, alpha: float):
    """Out-of-fold ridge regression predictions on standardised features (numpy)."""
    import numpy as np

    out = np.zeros(len(y))
    for tr, te in folds:
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
        A, B = (X[tr] - mu) / sd, (X[te] - mu) / sd
        yc = y[tr] - y[tr].mean()
        n, d = A.shape
        if d > n:  # dual form
            w = A.T @ np.linalg.solve(A @ A.T + alpha * np.eye(n), yc)
        else:
            w = np.linalg.solve(A.T @ A + alpha * np.eye(d), A.T @ yc)
        out[te] = B @ w + y[tr].mean()
    return out


def spearman(a, b) -> float:
    import numpy as np

    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def run(args) -> None:
    import numpy as np

    from rg5.rq1.early import (
        POSITIONS,
        auroc,
        cluster_bootstrap_diff,
        cv_auroc,
        fit_predict,
        group_folds,
        oof_scores,
    )

    p0 = POSITIONS.index("prompt_last")
    targets = {}
    for p in args.targets:
        for ln in p.open():
            if ln.strip():
                t = json.loads(ln)
                targets[t["target_id"]] = t
    data = {}
    for m in MODELS:
        X = np.load(args.out / f"{m}_early.npy", mmap_mode="r")
        meta = [json.loads(ln) for ln in (args.out / f"{m}_early.jsonl").open()]
        data[m] = (X, {r["target_id"]: (i, r) for i, r in enumerate(meta)})
    common = sorted(
        set.intersection(
            *(
                {t for t, (_, r) in idx.items() if not r.get("truncated")}
                for _, idx in data.values()
            )
        )
        & targets.keys()
    )
    ref = data[MODELS[0]][1]
    groups = [ref[t][1]["repo"] for t in common]
    folds = group_folds(groups)
    Y = {
        m: np.array([data[m][1][t][1]["outcome"] == "pass" for t in common], float) for m in MODELS
    }
    k_all = sum(Y.values())
    grid = [float(v) for v in args.l2_grid.split(",")]
    F = np.array([target_features(targets[t], ref[t][1]["prompt_tokens"]) for t in common])

    scores, layer_of, Xs, stacked, feat_s = {}, {}, {}, {}, {}
    for m in MODELS:
        X, idx = data[m]
        S = np.asarray(X[[idx[t][0] for t in common], p0], dtype=np.float32)  # [N, L, d]
        y = Y[m]
        s, chosen = np.zeros(len(y)), []
        s_f, s_fp = np.zeros(len(y)), np.zeros(len(y))
        for tr, te in folds:
            inner = group_folds([groups[i] for i in tr], seed=1)
            la, l2 = max(((la, l2) for la in range(0, S.shape[1], args.layer_step) for l2 in grid),
                         key=lambda c: cv_auroc(S[tr, c[0]], y[tr], inner, l2=c[1]))  # fmt: skip
            chosen.append(int(la))
            s[te] = fit_predict(S[tr, la], y[tr], S[te, la], l2=l2)
            o_tr = oof_scores(S[tr, la], y[tr], inner, l2=l2)  # stacking: features + probe
            s_f[te] = fit_predict(F[tr], y[tr], F[te])
            s_fp[te] = fit_predict(np.c_[F[tr], o_tr], y[tr], np.c_[F[te], s[te]])
        scores[m], feat_s[m], stacked[m] = s, s_f, s_fp
        layer_of[m] = max(set(chosen), key=chosen.count)  # modal layer, for CKA and k_all
        Xs[m] = S[:, layer_of[m]].copy()
        print(f"{m}: probe AUROC {auroc(y, s):.3f}, layers {chosen}", flush=True)

    out = {"n": len(common), "features": FEATURES, "layers": layer_of,
           "probe_auroc": {m: round(auroc(Y[m], scores[m]), 4) for m in MODELS},
           "score_spearman": {}, "cka": {}, "k_all_spearman": {}, "tracks": {}}  # fmt: skip
    for i, a in enumerate(MODELS):
        for b in MODELS[i + 1 :]:
            out["score_spearman"][f"{a}|{b}"] = round(spearman(scores[a], scores[b]), 4)
            out["cka"][f"{a}|{b}"] = round(linear_cka(Xs[a], Xs[b]), 4)
    for m in MODELS:
        pred = ridge_oof(Xs[m], k_all, folds, alpha=args.alpha)
        out["k_all_spearman"][m] = round(spearman(pred, k_all), 4)

    for m in MODELS:
        y, s = Y[m], scores[m]
        A = np.c_[np.ones(len(s)), (F - F.mean(0)) / (F.std(0) + 1e-9)]
        coef, *_ = np.linalg.lstsq(A, (s - s.mean()) / s.std(), rcond=None)
        fitted = A @ coef
        resid = (s - s.mean()) / s.std() - fitted
        r2 = 1 - resid.var() / ((s - s.mean()) / s.std()).var()
        feat_only = ridge_oof(F, y, folds, alpha=1.0)
        out["tracks"][m] = {
            "r2_features": round(float(r2), 4),
            "std_coef": {f: round(float(c), 4) for f, c in zip(FEATURES, coef[1:], strict=True)},
            "features_auroc": round(auroc(y, feat_only), 4),
            "residual_auroc": round(auroc(y, resid), 4),
            "residual_vs_chance": cluster_bootstrap_diff(y, resid, np.zeros(len(y)), groups),
            "features_logit_auroc": round(auroc(y, feat_s[m]), 4),
            "features_probe_auroc": round(auroc(y, stacked[m]), 4),
            "features_probe_vs_features": cluster_bootstrap_diff(y, stacked[m], feat_s[m], groups),
        }
    from rg5.rq2.shared import target_splits

    split_of = target_splits(args.targets)
    sp = np.array([split_of.get(t, "unknown") for t in common])
    out["by_split"] = {}
    for name in ("test", "dev"):
        mk = sp == name
        if not mk.any():
            continue
        g = [groups[i] for i in np.where(mk)[0]]
        out["by_split"][name] = {"n": int(mk.sum()), "models": {}}
        for m in MODELS:
            ym = Y[m][mk]
            out["by_split"][name]["models"][m] = {
                "probe_auroc": round(auroc(ym, scores[m][mk]), 4),
                "features_logit_auroc": round(auroc(ym, feat_s[m][mk]), 4),
                "features_probe_auroc": round(auroc(ym, stacked[m][mk]), 4),
                "features_probe_vs_features": cluster_bootstrap_diff(
                    ym, stacked[m][mk], feat_s[m][mk], g),
            }  # fmt: skip
    (args.out / "direction.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out))


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m rg5.rq2.direction")
    p.add_argument("--out", type=Path, required=True, help="early_study dir (inputs + output)")
    p.add_argument("--targets", type=Path, nargs="+", required=True)
    p.add_argument("--layer-step", type=int, default=4)
    p.add_argument("--l2-grid", default="10,100,1000,10000")
    p.add_argument("--alpha", type=float, default=1000.0, help="ridge strength for the k_all probe")
    run(p.parse_args(argv))


if __name__ == "__main__":
    main()
