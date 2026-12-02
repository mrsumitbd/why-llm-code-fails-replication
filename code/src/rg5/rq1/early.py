"""RQ1 addition (2026-11-11): does the model "know" early that its code will fail?

For every evaluated generation of a model, replay the prompt and the first generated tokens
(teacher forcing) and keep the residual stream at every layer at a few early positions:
the last prompt token (before anything is written) and generated tokens 16 and 64 (or the
last one, when the generation is shorter). Then train linear probes, one per position and
layer, to predict whether the generation passes its tests.

Rigour: folds are grouped by repository (no repo in both train and test); every probe is
compared with (a) the same probe trained on shuffled labels and (b) a metadata-only model
(granularity, dependencies, docstring, prompt length), so a hidden-state probe only counts
if it beats what is knowable without looking inside the model.

    python -m rg5.rq1.early capture --model qwen25-coder-7b --evals pilot/evaluations.jsonl.gz \
        --gens pilot/generations --out runs/rq1/early
    python -m rg5.rq1.early probe --model qwen25-coder-7b --out runs/rq1/early
    python -m rg5.rq1.early nested --model qwen25-coder-7b --out runs/rq1/early

`probe` reports every layer (the curves); `nested` gives the unbiased estimate: layer chosen
by inner CV inside each outer fold, and a repository bootstrap of probe+metadata vs metadata.
"""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

POSITIONS = ("prompt_last", "gen_16", "gen_64")
N_GEN = 64


def _open(p: Path):
    return gzip.open(p, "rt") if p.suffix == ".gz" else p.open()


def load_evals(path: Path, model: str, excluded: set[str]) -> list[dict]:
    rows = [json.loads(ln) for ln in _open(path) if ln.strip()]
    return [r for r in rows if r["model"] == model and r["target_id"] not in excluded]


def auroc(y, s) -> float:
    """Area under the ROC curve (ties averaged), numpy only."""
    import numpy as np

    y, s = np.asarray(y), np.asarray(s, dtype=float)
    order = s.argsort()
    ranks = np.empty(len(s))
    ranks[order] = np.arange(1, len(s) + 1)
    for v in np.unique(s):  # average ranks of ties
        m = s == v
        ranks[m] = ranks[m].mean()
    n1, n0 = y.sum(), len(y) - y.sum()
    if n1 == 0 or n0 == 0:
        return float("nan")
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def group_folds(groups: list[str], k: int = 5, seed: int = 0) -> list:
    """k folds with whole repositories assigned to one fold each (balanced by size)."""
    import random

    import numpy as np

    sizes: dict[str, int] = {}
    for g in groups:
        sizes[g] = sizes.get(g, 0) + 1
    repos = sorted(sizes, key=lambda g: (-sizes[g], g))
    random.Random(seed).shuffle(repos)
    repos.sort(key=lambda g: -sizes[g])
    load, assign = [0] * k, {}
    for g in repos:
        f = min(range(k), key=lambda i: load[i])
        assign[g], load[f] = f, load[f] + sizes[g]
    fold = np.array([assign[g] for g in groups])
    return [(np.where(fold != f)[0], np.where(fold == f)[0]) for f in range(k)]


def fit_predict(Xtr, ytr, Xte, l2: float = 1.0):
    """L2 logistic regression on standardized features (torch, LBFGS); test scores."""
    import torch

    Xtr, Xte = torch.as_tensor(Xtr, dtype=torch.float32), torch.as_tensor(Xte, dtype=torch.float32)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
    y = torch.as_tensor(ytr, dtype=torch.float32)
    w = torch.zeros(Xtr.shape[1], requires_grad=True)
    b = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], max_iter=200, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        z = Xtr @ w + b
        loss = torch.nn.functional.binary_cross_entropy_with_logits(z, y) + l2 * (w @ w) / len(y)
        loss.backward()
        return loss

    opt.step(closure)
    with torch.no_grad():
        return (Xte @ w + b).numpy()


def cv_auroc(X, y, folds, shuffle_seed: int | None = None, l2: float = 1.0) -> float:
    import numpy as np

    scores = np.zeros(len(y))
    for tr, te in folds:
        ytr = y[tr].copy()
        if shuffle_seed is not None:
            np.random.default_rng(shuffle_seed).shuffle(ytr)
        scores[te] = fit_predict(X[tr], ytr, X[te], l2=l2)
    return auroc(y, scores)


# ----------------------------------------------------------------------------- capture


def capture(args) -> None:
    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from rg5 import models
    from rg5.rq1.locate import load_gens
    from rg5.rq1.replay import prompt_ids

    spec, rev = models.get(args.model), models.pinned_revision(args.model)
    excluded = set()
    if args.excluded and args.excluded.exists():
        excluded = {ln.split(",")[0] for ln in args.excluded.read_text().splitlines()[1:]}
    evals = load_evals(args.evals, spec.key, excluded)
    gens = {k: v for k, v in load_gens(args.gens).items() if v.get("model") == spec.key}
    evals = [e for e in evals if e["gen_key"] in gens][: args.limit]

    tok = AutoTokenizer.from_pretrained(spec.hf_id, revision=rev)
    model = AutoModelForCausalLM.from_pretrained(
        spec.hf_id, revision=rev, torch_dtype=torch.bfloat16, device_map="cuda",
        attn_implementation="sdpa",
    ).eval()  # fmt: skip
    model.requires_grad_(False)

    vecs, meta = [], []
    for n, ev in enumerate(evals):
        g = gens[ev["gen_key"]]
        src = g["parts"][0] if g.get("fim_per_method") else g
        ids_p = prompt_ids(tok, src["prompt"], src.get("prompt_tokens"))
        gen_ids = src["token_ids"][:N_GEN]
        if not gen_ids:
            continue
        pos = [len(ids_p) - 1] + [len(ids_p) - 1 + min(k, len(gen_ids)) for k in (16, 64)]
        ids = torch.tensor([ids_p + gen_ids], device="cuda")
        keep: dict[int, torch.Tensor] = {}
        hooks = [
            layer.register_forward_hook(
                lambda _m, _i, o, i=i, keep=keep, pos=pos: keep.__setitem__(
                    i, (o[0] if isinstance(o, tuple) else o)[0, pos]
                )
            )
            for i, layer in enumerate(model.model.layers)
        ]  # block outputs only at the chosen positions; no logits (vocab up to 152k)
        with torch.no_grad():
            model.model(input_ids=ids)
        for h in hooks:
            h.remove()
        x = torch.stack([keep[i] for i in range(len(keep))], 1)  # [P, L, d]
        vecs.append(x.to(torch.float16).cpu().numpy())
        meta.append({k: ev.get(k) for k in ("gen_key", "target_id", "repo", "granularity",
                                            "n_deps", "has_docstring", "outcome", "truncated")}
                    | {"prompt_tokens": len(ids_p), "n_generated": len(src["token_ids"])})  # fmt: skip
        if n % 50 == 0:
            print(f"{n}/{len(evals)}", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    np.save(args.out / f"{spec.key}_early.npy", np.stack(vecs))
    with (args.out / f"{spec.key}_early.jsonl").open("w") as f:
        for m in meta:
            f.write(json.dumps(m) + "\n")
    print(json.dumps({"model": spec.key, "generations": len(meta)}))


# ----------------------------------------------------------------------------- probes


def probe(args) -> None:
    import numpy as np

    X = np.load(args.out / f"{args.model}_early.npy", mmap_mode="r")  # [N, P, L, d]
    meta = [json.loads(ln) for ln in (args.out / f"{args.model}_early.jsonl").open()]
    keep = [
        i for i, m in enumerate(meta) if not m.get("truncated")
    ]  # truncation is its own outcome
    meta = [meta[i] for i in keep]
    y = np.array([m["outcome"] == "pass" for m in meta], dtype=float)
    folds = group_folds([m["repo"] for m in meta])
    M = np.array([[m["granularity"] == "class", m["n_deps"] or 0, bool(m["has_docstring"]),
                   np.log1p(m["prompt_tokens"])] for m in meta], dtype=float)  # fmt: skip
    out = {"model": args.model, "n": len(y), "pass_rate": float(y.mean()),
           "metadata_auroc": cv_auroc(M, y, folds), "probes": []}  # fmt: skip
    for p, pname in enumerate(POSITIONS):
        for layer in range(X.shape[2]):
            Xl = np.asarray(X[keep, p, layer], dtype=np.float32)
            both = np.concatenate([Xl, M], 1)
            out["probes"].append({
                "position": pname, "layer": layer,
                "auroc": round(cv_auroc(Xl, y, folds), 4),
                "auroc_shuffled": round(cv_auroc(Xl, y, folds, shuffle_seed=layer), 4),
                "auroc_with_metadata": round(cv_auroc(both, y, folds), 4),
            })  # fmt: skip
        best = max((r for r in out["probes"] if r["position"] == pname), key=lambda r: r["auroc"])
        print(pname, "best layer", best, flush=True)
    (args.out / f"{args.model}_probe.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("model", "n", "pass_rate", "metadata_auroc")}))


def oof_scores(X, y, folds, l2: float = 1.0):
    """Out-of-fold probe scores."""
    import numpy as np

    s = np.zeros(len(y))
    for tr, te in folds:
        s[te] = fit_predict(X[tr], y[tr], X[te], l2=l2)
    return s


def cluster_bootstrap_diff(y, s_a, s_b, groups, n_boot: int = 2000, seed: int = 0) -> dict:
    """AUROC(a) - AUROC(b) on the same examples, with a bootstrap over repositories."""
    import numpy as np

    rng = np.random.default_rng(seed)
    repos = sorted(set(groups))
    idx = {g: np.where(np.asarray(groups) == g)[0] for g in repos}
    diffs = []
    for _ in range(n_boot):
        pick = np.concatenate([idx[g] for g in rng.choice(repos, len(repos))])
        diffs.append(auroc(y[pick], s_a[pick]) - auroc(y[pick], s_b[pick]))
    diffs = np.array([d for d in diffs if not np.isnan(d)])
    est = auroc(y, s_a) - auroc(y, s_b)
    return {"diff": round(float(est), 4),
            "ci95": [round(float(np.quantile(diffs, 0.025)), 4),
                     round(float(np.quantile(diffs, 0.975)), 4)],
            "p_one_sided": round(float((diffs <= 0).mean()), 4)}  # fmt: skip


def nested(args) -> None:
    """Unbiased probe AUROC: the layer is chosen inside each outer training fold (inner
    grouped CV), then the probe on [hidden state + metadata] is compared with metadata alone
    by a repository-level bootstrap of the AUROC difference."""
    import numpy as np

    X = np.load(args.out / f"{args.model}_early.npy", mmap_mode="r")  # [N, P, L, d]
    meta = [json.loads(ln) for ln in (args.out / f"{args.model}_early.jsonl").open()]
    keep = [i for i, m in enumerate(meta) if not m.get("truncated")]
    meta = [meta[i] for i in keep]
    y = np.array([m["outcome"] == "pass" for m in meta], dtype=float)
    groups = [m["repo"] for m in meta]
    folds = group_folds(groups)
    M = np.array([[m["granularity"] == "class", m["n_deps"] or 0, bool(m["has_docstring"]),
                   np.log1p(m["prompt_tokens"])] for m in meta], dtype=float)  # fmt: skip
    s_meta = oof_scores(M, y, folds)
    out = {"model": args.model, "n": len(y), "metadata_auroc": round(auroc(y, s_meta), 4),
           "positions": {}}  # fmt: skip
    layers = range(0, X.shape[2], args.layer_step)
    for p, pname in enumerate(POSITIONS):
        Xp = np.asarray(X[keep, p], dtype=np.float32)  # [N, L, d]
        s_probe, s_both, chosen = np.zeros(len(y)), np.zeros(len(y)), []
        for tr, te in folds:
            inner = group_folds([groups[i] for i in tr], seed=1)
            best = max(layers, key=lambda la: cv_auroc(Xp[tr, la], y[tr], inner))
            chosen.append(int(best))
            s_probe[te] = fit_predict(Xp[tr, best], y[tr], Xp[te, best])
            both = np.concatenate([Xp[:, best], M], 1)
            s_both[te] = fit_predict(both[tr], y[tr], both[te])
        out["positions"][pname] = {
            "layers_chosen": chosen,
            "probe_auroc": round(auroc(y, s_probe), 4),
            "probe_plus_metadata_auroc": round(auroc(y, s_both), 4),
            "probe_plus_metadata_vs_metadata": cluster_bootstrap_diff(y, s_both, s_meta, groups),
        }
        print(pname, out["positions"][pname], flush=True)
    (args.out / f"{args.model}_nested.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({"model": args.model, "metadata_auroc": out["metadata_auroc"],
                      **{k: v["probe_plus_metadata_vs_metadata"] for k, v in out["positions"].items()}}))  # fmt: skip


def nested_tuned(args) -> None:
    """Nested estimate v2 (2026-11-15). v1 used one fixed, nearly unpenalised L2 for every
    probe, so with ~1,000 examples and d = 4,096 standardised features the probe overfits,
    and [hidden + metadata] in one model let the hidden features swamp the 4 metadata
    columns (combined model below metadata alone). v2, inside each outer fold:
    - inner grouped CV chooses the layer AND the L2 strength (grid --l2-grid);
    - stacking: a small logistic model on [metadata, inner out-of-fold probe score] is
      trained on the outer training fold and applied to the test fold's probe score.
    Reports probe alone, stacked probe+metadata, and stacked vs metadata (repo bootstrap)."""
    import numpy as np

    X = np.load(args.out / f"{args.model}_early.npy", mmap_mode="r")
    meta = [json.loads(ln) for ln in (args.out / f"{args.model}_early.jsonl").open()]
    keep = [i for i, m in enumerate(meta) if not m.get("truncated")]
    meta = [meta[i] for i in keep]
    y = np.array([m["outcome"] == "pass" for m in meta], dtype=float)
    groups = [m["repo"] for m in meta]
    folds = group_folds(groups)
    M = np.array([[m["granularity"] == "class", m["n_deps"] or 0, bool(m["has_docstring"]),
                   np.log1p(m["prompt_tokens"])] for m in meta], dtype=float)  # fmt: skip
    s_meta = oof_scores(M, y, folds)
    grid = [float(v) for v in args.l2_grid.split(",")]
    layers = range(0, X.shape[2], args.layer_step)
    out = {"model": args.model, "n": len(y), "metadata_auroc": round(auroc(y, s_meta), 4),
           "l2_grid": grid, "positions": {}}  # fmt: skip
    for p, pname in enumerate(POSITIONS):
        Xp = np.asarray(X[keep, p], dtype=np.float32)
        s_probe, s_stack, chosen = np.zeros(len(y)), np.zeros(len(y)), []
        for tr, te in folds:
            inner = group_folds([groups[i] for i in tr], seed=1)
            best = max(((la, l2) for la in layers for l2 in grid),
                       key=lambda c: cv_auroc(Xp[tr, c[0]], y[tr], inner, l2=c[1]))  # fmt: skip
            chosen.append([int(best[0]), best[1]])
            s_probe[te] = fit_predict(Xp[tr, best[0]], y[tr], Xp[te, best[0]], l2=best[1])
            oof_tr = oof_scores(Xp[tr, best[0]], y[tr], inner, l2=best[1])
            Ztr = np.concatenate([M[tr], oof_tr[:, None]], 1)
            Zte = np.concatenate([M[te], s_probe[te][:, None]], 1)
            s_stack[te] = fit_predict(Ztr, y[tr], Zte)
        out["positions"][pname] = {
            "chosen_layer_l2": chosen,
            "probe_auroc": round(auroc(y, s_probe), 4),
            "stacked_auroc": round(auroc(y, s_stack), 4),
            "probe_vs_metadata": cluster_bootstrap_diff(y, s_probe, s_meta, groups),
            "stacked_vs_metadata": cluster_bootstrap_diff(y, s_stack, s_meta, groups),
        }
        print(pname, out["positions"][pname], flush=True)
    (args.out / f"{args.model}_nested_v2.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({"model": args.model, "metadata_auroc": out["metadata_auroc"],
                      **{k: v["stacked_vs_metadata"] for k, v in out["positions"].items()}}))  # fmt: skip


def text_features(prompt: str, dim: int = 1 << 14, tail: int = 1500):
    """Hashed bag of word unigrams and bigrams, log(1 + count), over the whole prompt and,
    in a separate namespace, over its last `tail` characters (the target's signature and
    docstring sit there). Deterministic (crc32), no fitted vocabulary, so no leakage."""
    import itertools
    import re
    import zlib

    import numpy as np

    v = np.zeros(2 * dim, dtype=np.float32)
    for k, text in enumerate((prompt, prompt[-tail:])):
        w = re.findall(r"[A-Za-z_][A-Za-z0-9_]*|\d+|[^\sA-Za-z0-9_]", text)
        for t in w + [a + " " + b for a, b in itertools.pairwise(w)]:
            v[k * dim + zlib.crc32(t.encode()) % dim] += 1
    return np.log1p(v)


def text_baseline(args) -> None:
    """Is the early probe more than prompt wording? (2026-11-15, Sumit agreed.) Nested,
    repo-grouped comparison of three stacked models over the same examples:
      meta+text        metadata + out-of-fold score of a text classifier on the prompt
      meta+text+probe  the same + out-of-fold hidden-state probe score
    with the text classifier's L2 and the probe's layer and L2 chosen by inner CV. The key
    test is meta+text+probe vs meta+text (repo bootstrap)."""
    import numpy as np

    from rg5.rq1.locate import load_gens

    X = np.load(args.out / f"{args.model}_early.npy", mmap_mode="r")
    meta = [json.loads(ln) for ln in (args.out / f"{args.model}_early.jsonl").open()]
    keep = [i for i, m in enumerate(meta) if not m.get("truncated")]
    meta = [meta[i] for i in keep]
    gens = load_gens(args.gens)

    def prompt_of(gk):
        g = gens[gk]
        return (g["parts"][0] if g.get("fim_per_method") else g)["prompt"]

    T = np.stack([text_features(prompt_of(m["gen_key"])) for m in meta])
    T = T[:, T[:].any(0)]  # drop empty hash buckets
    y = np.array([m["outcome"] == "pass" for m in meta], dtype=float)
    groups = [m["repo"] for m in meta]
    folds = group_folds(groups)
    M = np.array([[m["granularity"] == "class", m["n_deps"] or 0, bool(m["has_docstring"]),
                   np.log1p(m["prompt_tokens"])] for m in meta], dtype=float)  # fmt: skip
    s_meta = oof_scores(M, y, folds)
    grid = [float(v) for v in args.l2_grid.split(",")]
    layers = range(0, X.shape[2], args.layer_step)
    p = POSITIONS.index("prompt_last")
    Xp = np.asarray(X[keep, p], dtype=np.float32)
    s_text, s_mt, s_mtp, s_probe = (np.zeros(len(y)) for _ in range(4))
    chosen = []
    for tr, te in folds:
        inner = group_folds([groups[i] for i in tr], seed=1)
        l2t = max(grid, key=lambda l2: cv_auroc(T[tr], y[tr], inner, l2=l2))
        la, l2p = max(((la, l2) for la in layers for l2 in grid),
                      key=lambda c: cv_auroc(Xp[tr, c[0]], y[tr], inner, l2=c[1]))  # fmt: skip
        chosen.append({"text_l2": l2t, "layer": int(la), "probe_l2": l2p})
        s_text[te] = fit_predict(T[tr], y[tr], T[te], l2=l2t)
        s_probe[te] = fit_predict(Xp[tr, la], y[tr], Xp[te, la], l2=l2p)
        ot = oof_scores(T[tr], y[tr], inner, l2=l2t)
        op = oof_scores(Xp[tr, la], y[tr], inner, l2=l2p)
        s_mt[te] = fit_predict(np.c_[M[tr], ot], y[tr], np.c_[M[te], s_text[te]])
        s_mtp[te] = fit_predict(np.c_[M[tr], ot, op], y[tr],
                                np.c_[M[te], s_text[te], s_probe[te]])  # fmt: skip
    out = {"model": args.model, "n": len(y), "text_dims": int(T.shape[1]), "folds": chosen,
           "metadata_auroc": round(auroc(y, s_meta), 4),
           "text_auroc": round(auroc(y, s_text), 4),
           "probe_auroc": round(auroc(y, s_probe), 4),
           "meta_text_auroc": round(auroc(y, s_mt), 4),
           "meta_text_probe_auroc": round(auroc(y, s_mtp), 4),
           "probe_vs_text": cluster_bootstrap_diff(y, s_probe, s_text, groups),
           "meta_text_vs_meta": cluster_bootstrap_diff(y, s_mt, s_meta, groups),
           "meta_text_probe_vs_meta_text": cluster_bootstrap_diff(y, s_mtp, s_mt, groups)}  # fmt: skip
    (args.out / f"{args.model}_text_baseline.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "folds"}))


def baselines(args) -> None:
    """Is the early probe the model's own knowledge, or what any representation of the prompt
    carries? (2026-11-15.) For the subject model's prompt_last probe, compare against:
      text            hashed prompt n-grams (text_features)
      unixcoder       an off-the-shelf code embedding of the prompt (rg5.rq1.embed)
      <other model>   another study model's own prompt_last residual for the same target
                      (layer and L2 chosen by inner CV, like the probe)
    For each baseline b: own probe vs b, and stacked meta+b+own vs meta+b (repo bootstrap).
    All comparisons use the same rows: targets present (not truncated) for the subject model
    and present in every other model's capture."""
    import numpy as np

    from rg5.rq1.locate import load_gens

    p0 = POSITIONS.index("prompt_last")

    def load(model):
        Xm = np.load(args.out / f"{model}_early.npy", mmap_mode="r")
        mm = [json.loads(ln) for ln in (args.out / f"{model}_early.jsonl").open()]
        return Xm, mm

    X, meta = load(args.model)
    others = [o for o in args.others.split(",") if o and o != args.model]
    other_idx = {}
    for o in others:
        _, mo = load(o)
        other_idx[o] = {m["target_id"]: i for i, m in enumerate(mo)}
    rows = [i for i, m in enumerate(meta) if not m.get("truncated")
            and all(m["target_id"] in other_idx[o] for o in others)]  # fmt: skip
    meta = [meta[i] for i in rows]
    y = np.array([m["outcome"] == "pass" for m in meta], dtype=float)
    groups = [m["repo"] for m in meta]
    folds = group_folds(groups)
    M = np.array([[m["granularity"] == "class", m["n_deps"] or 0, bool(m["has_docstring"]),
                   np.log1p(m["prompt_tokens"])] for m in meta], dtype=float)  # fmt: skip
    grid = [float(v) for v in args.l2_grid.split(",")]
    own = np.asarray(X[rows, p0], dtype=np.float32)  # [N, L, d]

    feats: dict[str, np.ndarray] = {}
    gens = load_gens(args.gens)
    T = np.stack([text_features((gens[m["gen_key"]]["parts"][0] if gens[m["gen_key"]].get(
        "fim_per_method") else gens[m["gen_key"]])["prompt"]) for m in meta])  # fmt: skip
    feats["text"] = T[:, T.any(0)]
    if args.embed and args.embed.exists():
        e = np.load(args.embed)
        pos = {k: i for i, k in enumerate(e["gen_keys"].tolist())}
        feats["unixcoder"] = e["X"][[pos[m["gen_key"]] for m in meta]].astype(np.float32)
    for o in others:
        Xo, _ = load(o)
        feats[o] = np.asarray(
            Xo[[other_idx[o][m["target_id"]] for m in meta], p0], dtype=np.float32
        )

    def pick(F, tr, inner):
        """(layer or None, l2) by inner CV; F is [N, d] or [N, L, d]."""
        if F.ndim == 2:
            return None, max(grid, key=lambda l2: cv_auroc(F[tr], y[tr], inner, l2=l2))
        layers = range(0, F.shape[1], args.layer_step)
        return max(((la, l2) for la in layers for l2 in grid),
                   key=lambda c: cv_auroc(F[tr, c[0]], y[tr], inner, l2=c[1]))  # fmt: skip

    def view(F, la):
        return F if la is None else F[:, la]

    s_meta = oof_scores(M, y, folds)
    s_own = np.zeros(len(y))
    sc = {b: {k: np.zeros(len(y)) for k in ("alone", "meta_b", "meta_b_own")} for b in feats}
    chosen = {b: [] for b in ["own", *feats]}
    for tr, te in folds:
        inner = group_folds([groups[i] for i in tr], seed=1)
        la, l2 = pick(own, tr, inner)
        chosen["own"].append([la, l2])
        Fo = view(own, la)
        s_own[te] = fit_predict(Fo[tr], y[tr], Fo[te], l2=l2)
        o_tr = oof_scores(Fo[tr], y[tr], inner, l2=l2)
        for b, F in feats.items():
            lb, l2b = pick(F, tr, inner)
            chosen[b].append([lb, l2b])
            Fb = view(F, lb)
            sc[b]["alone"][te] = fit_predict(Fb[tr], y[tr], Fb[te], l2=l2b)
            b_tr = oof_scores(Fb[tr], y[tr], inner, l2=l2b)
            sc[b]["meta_b"][te] = fit_predict(
                np.c_[M[tr], b_tr], y[tr], np.c_[M[te], sc[b]["alone"][te]]
            )
            sc[b]["meta_b_own"][te] = fit_predict(np.c_[M[tr], b_tr, o_tr], y[tr],
                                                  np.c_[M[te], sc[b]["alone"][te], s_own[te]])  # fmt: skip
        print(f"fold done: {chosen['own'][-1]}", flush=True)
    out = {"model": args.model, "n": len(y), "metadata_auroc": round(auroc(y, s_meta), 4),
           "own_probe_auroc": round(auroc(y, s_own), 4), "chosen": chosen, "baselines": {}}  # fmt: skip
    for b in feats:
        out["baselines"][b] = {
            "auroc": round(auroc(y, sc[b]["alone"]), 4),
            "meta_b_auroc": round(auroc(y, sc[b]["meta_b"]), 4),
            "meta_b_own_auroc": round(auroc(y, sc[b]["meta_b_own"]), 4),
            "own_vs_b": cluster_bootstrap_diff(y, s_own, sc[b]["alone"], groups),
            "meta_b_own_vs_meta_b": cluster_bootstrap_diff(
                y, sc[b]["meta_b_own"], sc[b]["meta_b"], groups
            ),
        }
    if getattr(args, "targets", None):  # test confirmatory, dev replication (2026-11-15)
        from rg5.rq2.shared import target_splits

        split_of = target_splits(args.targets)
        sp = np.array([split_of.get(m["target_id"], "unknown") for m in meta])
        out["by_split"] = {}
        for name in ("test", "dev"):
            mk = sp == name
            if not mk.any():
                continue
            g = [groups[i] for i in np.where(mk)[0]]
            ym = y[mk]
            out["by_split"][name] = {
                "n": int(mk.sum()), "metadata_auroc": round(auroc(ym, s_meta[mk]), 4),
                "own_probe_auroc": round(auroc(ym, s_own[mk]), 4),
                "baselines": {b: {
                    "auroc": round(auroc(ym, sc[b]["alone"][mk]), 4),
                    "own_vs_b": cluster_bootstrap_diff(ym, s_own[mk], sc[b]["alone"][mk], g),
                    "meta_b_own_vs_meta_b": cluster_bootstrap_diff(
                        ym, sc[b]["meta_b_own"][mk], sc[b]["meta_b"][mk], g),
                } for b in feats},
            }  # fmt: skip
    (args.out / f"{args.model}_baselines.json").write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps({k: v for k, v in out.items() if k != "chosen"}))


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m rg5.rq1.early")
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("capture")
    c.add_argument("--model", required=True)
    c.add_argument("--evals", type=Path, required=True)
    c.add_argument("--gens", type=Path, required=True)
    c.add_argument("--excluded", type=Path, default=Path("pilot/oracle_excluded.csv"))
    c.add_argument("--out", type=Path, default=Path("runs/rq1/early"))
    c.add_argument("--limit", type=int)
    q = sub.add_parser("probe")
    q.add_argument("--model", required=True)
    q.add_argument("--out", type=Path, default=Path("runs/rq1/early"))
    n = sub.add_parser("nested")
    n.add_argument("--model", required=True)
    n.add_argument("--out", type=Path, default=Path("runs/rq1/early"))
    n.add_argument("--layer-step", type=int, default=2, help="search every k-th layer")
    t = sub.add_parser("nested-tuned")
    t.add_argument("--model", required=True)
    t.add_argument("--out", type=Path, default=Path("runs/rq1/early"))
    t.add_argument("--layer-step", type=int, default=4, help="search every k-th layer")
    t.add_argument("--l2-grid", default="10,100,1000,10000")
    b = sub.add_parser("text-baseline")
    b.add_argument("--model", required=True)
    b.add_argument("--gens", type=Path, required=True)
    b.add_argument("--out", type=Path, default=Path("runs/rq1/early"))
    b.add_argument("--layer-step", type=int, default=4)
    b.add_argument("--l2-grid", default="10,100,1000,10000")
    c2 = sub.add_parser("baselines")
    c2.add_argument("--model", required=True)
    c2.add_argument("--gens", type=Path, required=True)
    c2.add_argument("--out", type=Path, default=Path("runs/rq1/early"))
    c2.add_argument("--others", default="", help="comma-separated other study models")
    c2.add_argument("--embed", type=Path, help="rg5.rq1.embed output (.npz)")
    c2.add_argument("--targets", type=Path, nargs="*", help="frozen target files: per-split report")
    c2.add_argument("--layer-step", type=int, default=4)
    c2.add_argument("--l2-grid", default="10,100,1000,10000")
    args = p.parse_args(argv)
    {"capture": capture, "probe": probe, "nested": nested, "nested-tuned": nested_tuned,
     "text-baseline": text_baseline, "baselines": baselines}[args.cmd](args)  # fmt: skip


if __name__ == "__main__":
    main()
