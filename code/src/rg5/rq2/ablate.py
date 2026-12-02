"""RQ2c causal test: is the "attribute does not exist" direction used by the model?

rg5.rq1.attrprobe shows that the residual stream at the position that emits an attribute
name linearly encodes whether that attribute exists in the repository (main study, all five
models, AUROC .87-.93, above the model's own confidence). This module tests whether that
representation is causal for the output or only readable (Sumit approved directions
cross-fitted on test, 2026-11-15; abliteration as the RQ2c causal test, 2026-11-14).

1. directions (CPU): at the probe's modal layer, the difference-in-means direction
   d = mean(missing) - mean(existing), unit norm, estimated with repository-grouped folds:
   each read gets the direction fitted on the other folds' repositories (cross-fitting).
   Also per fold: the training mean projection `mu`, the class gap `gap` (projection of the
   mean difference), held-out projection AUROC (sanity), and R random unit directions with
   their own mean projections (baseline). First occurrence of each attribute per generation,
   as in the probe.
2. run (GPU): for every missing-attribute read and a seeded sample of existing reads, the
   prefix is cached and the last position is re-run with one edit (one-token forwards):
   - mean_ablate: projection on d at the layer set to the training mean (removes the signal);
   - abliterate: projection on d removed at every layer output (Arditi et al. 2024 style);
   - to_missing@a: + a * gap * d at the layer (a = 1, 2, 4);
   - to_existing@a: - a * gap * d at the layer.
   The same edit along each random direction (same magnitude) is the baseline. Recorded:
   change in log-probability of the emitted token, whether it stays top-1, and KL(base||edit).
   If the model uses the representation, pushing toward "missing" should lower confidence
   in the name (and flip some), and removing it from missing reads should raise confidence;
   effects must exceed the random-direction baseline.
3. report (CPU): per label and edit, mean change minus random with repo-bootstrap CIs, by
   split (test confirmatory, dev replication).

    python -m rg5.rq2.ablate directions --model qwen25-coder-7b --attr $RG5_WORK/rq2/attrprobe
    python -m rg5.rq2.ablate run --model qwen25-coder-7b --attr $RG5_WORK/rq2/attrprobe \
        --gens $RG5_WORK/study/generations --out $RG5_WORK/rq2/ablate
    python -m rg5.rq2.ablate report --rows $RG5_WORK/rq2/ablate \
        --targets study/targets_test.jsonl study/targets_dev.jsonl --out .../ablate_summary.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ALPHAS = (1.0, 2.0, 4.0)


def first_occurrences(meta: list[dict]) -> list[int]:
    """Indices of the first read of each attribute name per generation (probe convention)."""
    order = sorted(range(len(meta)), key=lambda i: (meta[i]["gen_key"], meta[i]["token_index"]))
    seen, keep = set(), []
    for i in order:
        k = (meta[i]["gen_key"], meta[i]["attr"])
        if k not in seen:
            seen.add(k)
            keep.append(i)
    return sorted(keep)


def modal_layer(probe_json: Path) -> int:
    chosen = json.loads(probe_json.read_text())["layers_chosen"]
    return max(set(chosen), key=chosen.count)


def fit_directions(X, y, folds, n_random: int = 3, seed: int = 0) -> dict:
    """Cross-fitted difference-in-means directions. X [N, d] (one layer), y 1 = missing.

    Returns per fold: d (unit), mu (training mean projection), gap (class-mean gap along d),
    random unit directions R [n_random, d] with their training mean projections, and the
    fold index of every example."""
    import numpy as np

    from rg5.rq1.early import auroc

    rng = np.random.default_rng(seed)
    R = rng.standard_normal((n_random, X.shape[1]))
    R /= np.linalg.norm(R, axis=1, keepdims=True)
    fold_of = np.zeros(len(y), dtype=int)
    D, MU, GAP, RMU, proj = [], [], [], [], np.zeros(len(y))
    for f, (tr, te) in enumerate(folds):
        fold_of[te] = f
        Xt, yt = X[tr], y[tr]
        diff = Xt[yt == 1].mean(0) - Xt[yt == 0].mean(0)
        d = diff / np.linalg.norm(diff)
        D.append(d)
        MU.append(float((Xt @ d).mean()))
        GAP.append(float(diff @ d))
        RMU.append((Xt @ R.T).mean(0))
        proj[te] = X[te] @ d
    return {"D": np.array(D), "mu": np.array(MU), "gap": np.array(GAP), "R": R,
            "rmu": np.array(RMU), "fold_of": fold_of,
            "heldout_auroc": float(auroc(y, proj))}  # fmt: skip


def directions(args) -> None:
    import numpy as np

    from rg5.rq1.early import group_folds

    X = np.load(args.attr / f"{args.model}_attr.npy", mmap_mode="r")
    meta = [json.loads(ln) for ln in (args.attr / f"{args.model}_attr.jsonl").open()]
    keep = first_occurrences(meta)
    layer = args.layer if args.layer is not None else modal_layer(
        args.attr / f"{args.model}_attr_probe.json")  # fmt: skip
    Xl = np.asarray(X[keep, layer], dtype=np.float32)
    m = [meta[i] for i in keep]
    y = np.array([r["label"] == 0 for r in m], dtype=float)
    folds = group_folds([r["repo"] for r in m])
    fit = fit_directions(Xl, y, folds, n_random=args.n_random)
    out = args.out / f"{args.model}_directions.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, layer=layer, index=np.array(keep), **fit)
    print(json.dumps({"model": args.model, "layer": layer, "n": len(y), "missing": int(y.sum()),
                      "heldout_auroc": round(fit["heldout_auroc"], 4),
                      "gap": [round(float(g), 3) for g in fit["gap"]]}))  # fmt: skip


def edits(alphas=ALPHAS) -> list[tuple[str, str, float]]:
    """(name, kind, alpha) of the interventions; kind in mean_ablate, abliterate, shift."""
    out = [("mean_ablate", "mean_ablate", 0.0), ("abliterate", "abliterate", 0.0)]
    out += [(f"to_missing@{a:g}", "shift", a) for a in alphas]
    out += [(f"to_existing@{a:g}", "shift", -a) for a in alphas]
    return out


def apply_edit(x, kind: str, d, mu: float, gap: float, alpha: float):
    """Edited copy of residual vector(s) x (float tensor or array) along unit direction d."""
    p = (x * d).sum(-1, keepdims=True)
    if kind == "mean_ablate":
        return x + (mu - p) * d
    if kind == "abliterate":
        return x - p * d
    return x + alpha * gap * d


def prefix_lengths(tok, token_ids: list[int]) -> list[int]:
    """len(decode(token_ids[: i + 1])) for every i (what rg5.rq1.replay.char_to_token uses)."""
    return [len(tok.decode(token_ids[: i + 1], skip_special_tokens=True))
            for i in range(len(token_ids))]  # fmt: skip


def token_at(lengths: list[int], char_start: int) -> int | None:
    """char_to_token on precomputed prefix lengths: first token reaching past char_start."""
    prev = 0
    for i, n in enumerate(lengths):
        if n > char_start >= prev:
            return i
        prev = n
    return None


def resolve_parts(labels: Path, model: str, wanted: set, gens: dict, lengths) -> dict:
    """(gen_key, attr, token_index) -> [part, ...] for the captured reads.

    The capture metadata has no `part` (class targets are generated in parts); the label
    rows do, with a character offset that maps to the token index exactly as in capture.
    `wanted` is the set of (gen_key, attr) to resolve; `lengths(token_ids)` gives the prefix
    lengths, computed once per generated part (char_to_token per label is quadratic and
    took hours with CodeLlama's tokenizer)."""
    out: dict = {}
    cache: dict = {}
    for ln in labels.open():
        if not ln.strip():
            continue
        r = json.loads(ln)
        if (
            r["model"] != model
            or (r["gen_key"], r["attr"]) not in wanted
            or r["gen_key"] not in gens
        ):
            continue
        g, part = gens[r["gen_key"]], r.get("part")
        key = (r["gen_key"], part)
        if key not in cache:
            src = g if part is None else g["parts"][part]
            cache[key] = lengths(src["token_ids"])
        t = token_at(cache[key], r["char_start"])
        if t is not None:
            lst = out.setdefault((r["gen_key"], r["attr"], t), [])
            if part not in lst:
                lst.append(part)
    return out


def run(args) -> None:
    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

    from rg5 import models
    from rg5.rq1.locate import load_gens
    from rg5.rq1.replay import prompt_ids
    from rg5.rq2.attention import RowSink

    spec, rev = models.get(args.model), models.pinned_revision(args.model)
    dz = np.load(args.out / f"{spec.key}_directions.npz")
    layer, index, fold_of = int(dz["layer"]), dz["index"], dz["fold_of"]
    meta = [json.loads(ln) for ln in (args.attr / f"{spec.key}_attr.jsonl").open()]
    m = [meta[i] for i in index]
    miss = [k for k, r in enumerate(m) if r["label"] == 0]
    have = [k for k, r in enumerate(m) if r["label"] != 0]
    rng = np.random.default_rng(args.seed)
    have = sorted(rng.choice(have, min(args.n_existing, len(have)), replace=False).tolist())
    todo = sorted(miss + have, key=lambda k: (m[k]["gen_key"], m[k]["token_index"]))[: args.limit]

    gens = load_gens(args.gens)
    tok = AutoTokenizer.from_pretrained(spec.hf_id, revision=rev)
    part_of = resolve_parts(args.attr / "labels.jsonl", spec.key,
                            {(m[k]["gen_key"], m[k]["attr"]) for k in todo}, gens,
                            lambda ids: prefix_lengths(tok, ids))  # fmt: skip
    print(f"parts resolved for {len(part_of)} reads", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        spec.hf_id, revision=rev, dtype=torch.bfloat16, device_map="cuda",
        attn_implementation="sdpa",
    ).eval()  # fmt: skip
    model.requires_grad_(False)
    blocks = model.model.layers
    st: dict = {"edit": None}

    def hook(i):
        def h(_m, _inp, out):
            e = st["edit"]
            if e is None or (e["layers"] is not None and i not in e["layers"]):
                return None
            x = out[0] if isinstance(out, tuple) else out
            x = x.clone()
            v = x[0, -1].float()
            x[0, -1] = apply_edit(v, e["kind"], e["d"], e["mu"], e["gap"], e["alpha"]).to(x.dtype)
            return (x, *out[1:]) if isinstance(out, tuple) else x

        return h

    hooks = [b.register_forward_hook(hook(i)) for i, b in enumerate(blocks)]

    def t_(a):
        return torch.tensor(a, device="cuda", dtype=torch.float32)

    plan = edits(tuple(args.alphas))
    rows, skipped = RowSink(args.out / f"{spec.key}.jsonl", resume=args.resume), {}
    done = rows.done("gen_key", "part", "token_index", "attr")
    for k in todo:
        r = m[k]
        parts = part_of.get((r["gen_key"], r["attr"], r["token_index"]), [])
        if len(parts) != 1:
            why = "part_unresolved" if not parts else "part_ambiguous"
            skipped[why] = skipped.get(why, 0) + 1
            continue
        part = parts[0]
        if (r["gen_key"], part, r["token_index"], r["attr"]) in done:
            skipped["already_done"] = skipped.get("already_done", 0) + 1
            continue
        g = gens.get(r["gen_key"])
        if g is None:
            skipped["no_generation"] = skipped.get("no_generation", 0) + 1
            continue
        src = g if part is None else g["parts"][part]
        gen_ids, t = src["token_ids"], r["token_index"]
        if tok.decode([gen_ids[t]]) != r["token"]:
            skipped["token_mismatch"] = skipped.get("token_mismatch", 0) + 1
            continue
        seq = prompt_ids(tok, src["prompt"], src.get("prompt_tokens")) + gen_ids[:t]
        if len(seq) > args.max_len:
            skipped["too_long"] = skipped.get("too_long", 0) + 1
            continue
        tid = gen_ids[t]
        cache = DynamicCache()
        with torch.no_grad():
            model.model(input_ids=torch.tensor([seq[:-1]], device="cuda"), past_key_values=cache,
                        use_cache=True)  # fmt: skip
        last, n = torch.tensor([[seq[-1]]], device="cuda"), len(seq) - 1

        def logp(edit, cache=cache, last=last, n=n):
            st["edit"] = edit
            with torch.no_grad():
                h = model.model(input_ids=last, past_key_values=cache, use_cache=True)
                lp = torch.log_softmax(model.lm_head(h.last_hidden_state[0, -1]).float(), -1)
            st["edit"] = None
            cache.crop(n - cache.get_seq_length())
            if cache.get_seq_length() != n:
                raise RuntimeError("cache length mismatch after crop")
            return lp

        def topk(lp, k=5):
            v, i = lp.topk(k)
            return [[tok.decode([int(j)]), round(float(x), 3)] for x, j in zip(v, i, strict=True)]

        f = int(fold_of[k])
        base = logp(None)
        b0 = float(base[tid])
        eff = {}
        for name, kind, a in plan:
            ls = None if kind == "abliterate" else {layer}
            dirs = [(dz["D"][f], float(dz["mu"][f]))]
            dirs += [(dz["R"][j], float(dz["rmu"][f][j])) for j in range(len(dz["R"]))]
            res, top_main = [], None
            for d, mu in dirs:
                lp = logp({"layers": ls, "kind": kind, "d": t_(d), "mu": mu,
                           "gap": float(dz["gap"][f]), "alpha": a})  # fmt: skip
                kl = float((base.exp() * (base - lp)).sum())
                res.append((float(lp[tid]) - b0, int(lp.argmax()) == tid, kl))
                if top_main is None:
                    top_main = topk(lp)
            rnd = res[1:]
            eff[name] = {"dlogp": round(res[0][0], 4), "top1": res[0][1], "kl": round(res[0][2], 4),
                         "dlogp_random": round(sum(x[0] for x in rnd) / len(rnd), 4) if rnd else None,
                         "kl_random": round(sum(x[2] for x in rnd) / len(rnd), 4) if rnd else None,
                         "top5": top_main}  # fmt: skip
        rows.append({key: r[key] for key in ("gen_key", "repo", "target_id", "attr", "label",
                                             "base_kind", "outcome", "token_index")}
                    | {"part": part, "layer": layer, "fold": f, "base_logprob": round(b0, 4),
                       "base_top1": int(base.argmax()) == tid, "token": r["token"],
                       "base_top5": topk(base), "effects": eff})  # fmt: skip
        del cache
        if len(rows) % 25 == 0:
            print(f"{len(rows)}/{len(todo)}", flush=True)
    for h in hooks:
        h.remove()
    rows.close()
    print(json.dumps({"model": spec.key, "layer": layer, "rows": len(rows), "skipped": skipped}))


def report(args) -> None:
    from rg5.rq2.report import _rows, cluster_ci
    from rg5.rq2.shared import target_splits

    split_of = target_splits(args.targets) if args.targets else {}
    out = {}
    for model, rows in _rows(args.rows).items():
        out[model] = {}
        for split in ("all", "test", "dev"):
            rs = [r for r in rows if split == "all" or split_of.get(r["target_id"]) == split]
            if not rs:
                continue
            res = {}
            for lab, name in ((0, "missing"), (1, "existing")):
                sub = [r for r in rs if (r["label"] == 0) == (lab == 0)]
                if not sub:
                    continue
                g = [r["repo"] for r in sub]
                block = {
                    "n": len(sub),
                    "base_top1": round(sum(r["base_top1"] for r in sub) / len(sub), 4),
                }
                for e in sub[0]["effects"]:
                    E = [r["effects"][e] for r in sub]
                    d = [x["dlogp"] for x in E]
                    dr = [
                        x["dlogp_random"] if x["dlogp_random"] is not None else float("nan")
                        for x in E
                    ]
                    block[e] = {
                        "dlogp": cluster_ci(d, g),
                        "dlogp_minus_random": cluster_ci([a - b for a, b in zip(d, dr, strict=True)], g),
                        "top1": round(sum(x["top1"] for x in E) / len(E), 4),
                        "kl": round(sum(x["kl"] for x in E) / len(E), 4),
                        "kl_random": round(sum(x["kl_random"] or 0 for x in E) / len(E), 4),
                    }  # fmt: skip
                res[name] = block
            out[model][split] = res
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1))
    print(json.dumps(out)[:4000])


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m rg5.rq2.ablate")
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("directions")
    a.add_argument("--model", required=True)
    a.add_argument(
        "--attr", type=Path, required=True, help="attrprobe dir (npy, jsonl, probe json)"
    )
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--layer", type=int, help="default: modal layer chosen by the nested probe")
    a.add_argument("--n-random", type=int, default=3)
    r = sub.add_parser("run")
    r.add_argument("--model", required=True)
    r.add_argument("--attr", type=Path, required=True)
    r.add_argument("--gens", type=Path, required=True)
    r.add_argument("--out", type=Path, required=True, help="has <model>_directions.npz")
    r.add_argument("--n-existing", type=int, default=400)
    r.add_argument("--alphas", type=float, nargs="+", default=list(ALPHAS),
                   help="shift strengths in units of the class gap")  # fmt: skip
    r.add_argument("--max-len", type=int, default=12_000)
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--limit", type=int)
    r.add_argument("--resume", action="store_true")
    q = sub.add_parser("report")
    q.add_argument("--rows", type=Path, required=True)
    q.add_argument("--targets", type=Path, nargs="*")
    q.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)
    {"directions": directions, "run": run, "report": report}[args.cmd](args)


if __name__ == "__main__":
    main()
