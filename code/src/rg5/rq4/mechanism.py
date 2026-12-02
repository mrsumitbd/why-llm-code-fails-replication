"""RQ4c mechanism: what does LoRA change inside the model at the tokens RQ1 found wrong?

RQ1/RQ2 found that a failing token lacks late-MLP support (direct logit attribution of the
last third of the MLPs onto the emitted token is 0.7-1.9 logits below a matched correct
token) and that the correcting information enters late. RQ4c found that LoRA on a random
band of layers repairs as much as LoRA on that late band. This module asks why: for every
RQ1 case (failing token and its matched control, test split) the base model's own
generation is replayed up to the token (teacher forcing) through the base weights and
through each LoRA variant's merged weights, and at the decision position we read

- log-probability of the emitted token, and of the reference token (what the original
  code has there) where there is one;
- per-layer DLA of attention and MLP outputs onto u_emit = W_U[emitted] - mean(W_U)
  (the RQ1 measure) and onto u_gap = W_U[reference] - W_U[emitted];
- the final-norm linearisation of rg5.rq3.sametoken (fold_norm).

The report compares, per variant and model, the change (LoRA - base) at error tokens with
the change at control tokens, and splits it by layer band (trained band vs the rest), so
the question "does LoRA close the late-MLP deficit, and from which layers" has numbers.

    python -m rg5.rq4.mechanism run --model qwen25-coder-7b --cases runs/rq3/test/cases.jsonl \
        --gens $RG5_WORK/study/generations --lora $RG5_WORK/rq4/lora \
        --variants base targeted all random --out $RG5_WORK/rq4/mechanism
    python -m rg5.rq4.mechanism report --rows $RG5_WORK/rq4/mechanism --lora $RG5_WORK/rq4/lora \
        --out runs/rq4/mechanism_summary.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def items_of(cases: list[dict]) -> list[dict]:
    span = ("gen_key", "target_id", "repo", "part", "char_start", "char_end", "token_text")
    out = []
    for n, c in enumerate(cases):
        out.append({"case": n, "role": "error", "reference": c.get("reference"),
                    "track": c.get("track"), "error_class": c.get("error_class"),
                    **{k: c.get(k) for k in span}})  # fmt: skip
        if c.get("control"):
            cc = c["control"]
            out.append({"case": n, "role": "control", "reference": None, "track": c.get("track"),
                        "error_class": c.get("error_class"), "repo": c.get("repo"),
                        **{k: cc.get(k) for k in span if k != "repo"}})  # fmt: skip
    return out


def run(args) -> None:  # noqa: C901
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from rg5 import models
    from rg5.rq1.locate import load_gens
    from rg5.rq1.replay import char_to_token, prompt_ids
    from rg5.rq2.attention import RowSink
    from rg5.rq3.sametoken import fold_norm

    spec, rev = models.get(args.model), models.pinned_revision(args.model)
    cases = [json.loads(ln) for ln in args.cases.open() if ln.strip()]
    cases = [c for c in cases if c["model"] == spec.key]
    items = items_of(cases)[: args.limit]
    gens = {k: v for k, v in load_gens(args.gens).items() if v.get("model") == spec.key}
    tok = AutoTokenizer.from_pretrained(spec.hf_id, revision=rev)

    def first_token(prefix_ids, text):
        base = tok.decode(prefix_ids[-8:], skip_special_tokens=True)
        a = tok(base, add_special_tokens=False).input_ids
        b = tok(base + text, add_special_tokens=False).input_ids
        k = next((j for j in range(min(len(a), len(b))) if a[j] != b[j]), min(len(a), len(b)))
        return b[k] if k < len(b) else None

    # resolve every item once (positions do not depend on the weights)
    prepared, skipped = [], {}
    for it in items:
        g = gens.get(it["gen_key"])
        if g is None:
            skipped["no_generation"] = skipped.get("no_generation", 0) + 1
            continue
        src = g if it.get("part") is None else g["parts"][it["part"]]
        gid = src["token_ids"]
        t = char_to_token(tok, gid, it["char_start"])  # as rg5.rq1.replay
        if t is None:
            skipped["no_position"] = skipped.get("no_position", 0) + 1
            continue
        piece = tok.decode([gid[t]]).strip()
        if not piece or not (piece in it["token_text"] or it["token_text"].startswith(piece)
                             or piece.startswith(it["token_text"][:1])):
            skipped["token_mismatch"] = skipped.get("token_mismatch", 0) + 1
            continue
        ids = prompt_ids(tok, src["prompt"], src.get("prompt_tokens")) + gid[:t]
        if len(ids) > args.max_len:
            skipped["too_long"] = skipped.get("too_long", 0) + 1
            continue
        ref_id = first_token(ids, it["reference"]) if it.get("reference") else None
        prepared.append((it, ids, gid[t], ref_id))
    print(f"{spec.key}: {len(prepared)} items, skipped {skipped}", flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    for variant in args.variants:
        path = spec.hf_id if variant == "base" else str(args.lora / spec.key / variant / "merged")
        kw = {"revision": rev} if variant == "base" else {}
        model = AutoModelForCausalLM.from_pretrained(
            path, dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa", **kw).eval()  # fmt: skip
        model.requires_grad_(False)
        L = model.config.num_hidden_layers
        st: dict = {}
        hooks = []
        for i, layer in enumerate(model.model.layers):
            def mk(kind, i=i):
                def h(_m, _inp, out):
                    x = out[0] if isinstance(out, tuple) else out
                    st[kind][i] = x[0, -1].float()
                return h
            hooks.append(layer.self_attn.register_forward_hook(mk("attn")))
            hooks.append(layer.mlp.register_forward_hook(mk("mlp")))
            hooks.append(layer.register_forward_hook(mk("resid")))
        W_U = model.lm_head.weight.float()
        mean_u = W_U.mean(0)
        rows = RowSink(args.out / f"{spec.key}_{variant}.jsonl", resume=True)
        done = rows.done("case", "role")
        for it, ids, emitted, ref_id in prepared:
            if (it["case"], it["role"]) in done:
                continue
            st.update(attn={}, mlp={}, resid={})
            with torch.no_grad():
                h = model.model(input_ids=torch.tensor([ids], device="cuda")).last_hidden_state[0, -1]
                lp = torch.log_softmax(model.lm_head(h).float(), -1)
            final = st["resid"][L - 1]
            dirs = {"emit": W_U[emitted] - mean_u}
            if ref_id is not None:
                dirs["gap"] = W_U[ref_id] - W_U[emitted]
            dla = {}
            for name, u in dirs.items():
                gdir, scale = fold_norm(model, u)
                s = float(scale(final))
                dla[name] = {"attn": [round(float(st["attn"][i] @ gdir) / s, 4) for i in range(L)],
                             "mlp": [round(float(st["mlp"][i] @ gdir) / s, 4) for i in range(L)]}  # fmt: skip
            rows.append({**{k: it[k] for k in ("case", "role", "track", "error_class", "repo",
                                                "target_id", "token_text")},
                         "variant": variant, "n_layers": L, "emitted": int(emitted), "ref_id": ref_id,
                         "lp_emitted": round(float(lp[emitted]), 4),
                         "lp_ref": round(float(lp[ref_id]), 4) if ref_id is not None else None,
                         "top1_is_emitted": int(lp.argmax()) == emitted,
                         "top1_is_ref": ref_id is not None and int(lp.argmax()) == ref_id,
                         "dla": dla})  # fmt: skip
        rows.close()
        for h in hooks:
            h.remove()
        del model
        torch.cuda.empty_cache()
        print(f"{spec.key} {variant}: done", flush=True)


def report(args) -> None:
    from rg5.rq2.report import cluster_ci

    out: dict = {}
    for f in sorted(args.rows.glob("*_base.jsonl")):
        model = f.name[: -len("_base.jsonl")]
        base = {(r["case"], r["role"]): r for r in map(json.loads, f.open())}
        out[model] = {}
        for vf in sorted(args.rows.glob(f"{model}_*.jsonl")):
            variant = vf.name[len(model) + 1 : -len(".jsonl")]
            if variant == "base":
                continue
            meta = json.loads((args.lora / model / variant / "meta.json").read_text())
            band = set(meta["layers"])
            rows = [r for r in map(json.loads, vf.open()) if (r["case"], r["role"]) in base]
            res = {}
            for role in ("error", "control"):
                rs = [r for r in rows if r["role"] == role]
                if not rs:
                    continue
                L = rs[0]["n_layers"]
                late = set(range(L - round(L / 3), L))
                g = [r["repo"] for r in rs]

                def d(fn, rs=rs):
                    return [fn(r) - fn(base[(r["case"], r["role"])]) for r in rs]

                res[role] = {
                    "n": len(rs),
                    "d_lp_emitted": cluster_ci(d(lambda r: r["lp_emitted"]), g),
                    "d_late_mlp_emit": cluster_ci(d(lambda r: sum(r["dla"]["emit"]["mlp"][i] for i in late)), g),
                    "d_late_attn_emit": cluster_ci(d(lambda r: sum(r["dla"]["emit"]["attn"][i] for i in late)), g),
                    "d_band_emit": cluster_ci(d(lambda r: sum(r["dla"]["emit"]["mlp"][i] + r["dla"]["emit"]["attn"][i] for i in band)), g),
                    "d_outside_band_emit": cluster_ci(d(lambda r: sum(r["dla"]["emit"]["mlp"][i] + r["dla"]["emit"]["attn"][i] for i in range(L) if i not in band)), g),
                    "still_top1": round(sum(r["top1_is_emitted"] for r in rs) / len(rs), 4),
                    "base_top1": round(sum(base[(r["case"], r["role"])]["top1_is_emitted"] for r in rs) / len(rs), 4),
                }  # fmt: skip
                withref = [r for r in rs if r.get("lp_ref") is not None]
                if withref:
                    gg = [r["repo"] for r in withref]
                    res[role]["d_gap_logprob"] = cluster_ci(
                        [(r["lp_ref"] - r["lp_emitted"]) - (base[(r["case"], r["role"])]["lp_ref"]
                         - base[(r["case"], r["role"])]["lp_emitted"]) for r in withref], gg)
                    res[role]["ref_top1"] = round(sum(r["top1_is_ref"] for r in withref) / len(withref), 4)
            res["band"] = sorted(band)
            out[model][variant] = res
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1))
    print(json.dumps(out)[:3000])


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m rg5.rq4.mechanism")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--model", required=True)
    r.add_argument("--cases", type=Path, required=True)
    r.add_argument("--gens", type=Path, required=True)
    r.add_argument("--lora", type=Path, required=True)
    r.add_argument("--variants", nargs="+", default=["base", "targeted", "all", "random"])
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--max-len", type=int, default=12_288)
    r.add_argument("--limit", type=int)
    q = sub.add_parser("report")
    q.add_argument("--rows", type=Path, required=True)
    q.add_argument("--lora", type=Path, required=True)
    q.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)
    {"run": run, "report": report}[args.cmd](args)


if __name__ == "__main__":
    main()
