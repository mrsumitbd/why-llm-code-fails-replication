"""RQ3 same-token test: what does repository context change at the token where the model
went wrong? (Plan agreed with Sumit, 2026-11-17.)

For every RQ1 case (the failing token and its matched control) we keep the generation
fixed up to that token (teacher forcing) and swap the prompt for each RQ3 condition
(rg5.rq3.prompts: none, rag, cag, kag, the pairs, all three, all three in reverse order,
oracle, and noise of one/two/three segments' length). The "none" part of the prompt is
byte-identical in every condition, so any change at the token is caused by the inserted
context. At the decision position we read, per condition:

- outcome: log-probability and rank of the emitted (wrong) token and of the reference
  token (what the original code has at that point), and the top-1 token;
- layer timeline: per layer, the logit lens (and tuned lens if --lens) gap
  reference - emitted, i.e. the layer where the right token overtakes the wrong one;
- direct logit attribution of attention and MLP outputs per layer onto the direction
  u = W_U[reference] - W_U[emitted] (W_U[emitted] - mean when there is no reference);
- source attribution: every head's contribution to u split by the key position it reads
  (attention weight x value projected through W_O and the linearised final norm), summed
  per prompt part: each context segment, the target file, the rest of the template and
  the generated prefix; plus attention mass per part. The parts sum to the head output.

Where a condition moves the token (top-1 no longer the emitted token, or the gap rises by
more than --fix-margin logits), two causal checks follow:

- segment knockout: attention from the decision position to one segment (all layers),
  and to the whole inserted context in early/mid/late/all layers, is removed
  (rg5.rq2.editor) and we record how much of the change remains;
- residual patching: the condition's residual stream at the decision position is written
  into the "none" run one layer at a time; the recovered share per layer says from which
  layer the context's effect is present.

    python -m rg5.rq3.sametoken prep --cases runs/rq1/dev/cases_attn.jsonl \
        --evals runs/study/evals/dev.jsonl --targets study/targets_dev.jsonl \
        --out runs/rq3/dev/cases.jsonl
    python -m rg5.rq3.sametoken run --model qwen25-coder-7b --cases runs/rq3/dev/cases.jsonl \
        --contexts runs/rq3/contexts_dev.jsonl --gens $RG5_WORK/study/generations \
        --out $RG5_WORK/rq3/dev/sametoken [--lens $RG5_WORK/rq2/lens]
"""

from __future__ import annotations

import argparse
import difflib
import json
import textwrap
from pathlib import Path

ALL_CONDITIONS = ("none", "rag", "cag", "kag", "cag+rag", "kag+rag", "kag+cag", "kag+cag+rag",
                  "rev:kag+cag+rag", "oracle", "noise1", "noise2", "noise3")  # fmt: skip
CONTROL_CONDITIONS = ("none", "kag+cag+rag", "oracle", "noise3")


# ----------------------------------------------------------------------------- prep


def reference_token(code: str, ref: str, line_index: int, token_text: str, track: str):
    """The Python token the original code has where the generation has the analysed token:
    the aligned token of an equal-length replacement (token track), or the first token of
    the reference side of the divergence (divergence track). None if there is none."""
    from rg5.rq1.locate import code_tokens

    a, b = code_tokens(code), code_tokens(ref)
    if not a or not b:
        return None
    lines = code.splitlines()
    i = next((k for k, t in enumerate(a) if t[1] == line_index
              and lines[t[1]][t[2]:t[3]] == token_text), None)  # fmt: skip
    if i is None:
        return None
    sm = difflib.SequenceMatcher(None, [t[0] for t in a], [t[0] for t in b], autojunk=False)
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if not (i1 <= i < i2) or tag == "equal":
            continue
        if tag == "replace" and i2 - i1 == j2 - j1:
            r = b[j1 + i - i1][0]
        elif track == "divergence" and i == i1 and j1 < len(b):
            r = b[j1][0]
        else:
            return None
        return r if r != token_text else None
    return None


def prep(args) -> None:
    targets = {json.loads(ln)["target_id"]: json.loads(ln) for ln in args.targets.open()}
    evals = {}
    for ln in args.evals.open():
        if ln.strip():
            e = json.loads(ln)
            evals[e["gen_key"]] = e
    n = n_ref = 0
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as f:
        for ln in args.cases.open():
            c = json.loads(ln)
            ev, ref = evals.get(c["gen_key"]), None
            if ev and ev.get("generated") and c.get("kind") != "syntax":
                try:
                    ref = reference_token(textwrap.dedent(ev["generated"]),
                                          textwrap.dedent(targets[c["target_id"]]["ground_truth"]),
                                          c["line_index"], c["token_text"], c["track"])  # fmt: skip
                except (IndexError, SyntaxError, ValueError):
                    ref = None
            c["reference"] = c.get("correct") or ref
            n += 1
            n_ref += c["reference"] is not None
            f.write(json.dumps(c) + "\n")
    print(json.dumps({"cases": n, "with_reference": n_ref}))


# ----------------------------------------------------------------------------- run


class Reader:
    """Hooks on every layer: at the last position, the residual, attention and MLP outputs;
    the attention row of every head recomputed from q/k/v (rotary, GQA, sliding window);
    and, given a direction g (final-norm weight folded in), each head's contribution split
    by key position and summed over position groups."""

    def __init__(self, model):
        import torch

        from rg5.rq1.attend import _rotate_half

        self.torch, self.rot, self.model = torch, _rotate_half, model
        cfg = model.config
        self.L = cfg.num_hidden_layers
        self.H = cfg.num_attention_heads
        self.KV = getattr(cfg, "num_key_value_heads", self.H)
        self.dh = getattr(cfg, "head_dim", None) or cfg.hidden_size // self.H
        self.win = getattr(cfg, "sliding_window", None)
        if getattr(cfg, "use_sliding_window", True) is False:
            self.win = None
        self.st: dict = {}
        self.hooks = []
        for i, layer in enumerate(model.model.layers):
            self.hooks.append(layer.register_forward_hook(self._out("resid", i)))
            self.hooks.append(layer.self_attn.register_forward_hook(self._out("attn", i)))
            self.hooks.append(layer.mlp.register_forward_hook(self._out("mlp", i)))
            self.hooks.append(layer.self_attn.register_forward_pre_hook(
                lambda m, a, kw, i=i: self._pre_attn(m, a, kw, i), with_kwargs=True))  # fmt: skip

    def remove(self):
        for h in self.hooks:
            h.remove()

    def _out(self, kind, i):
        def hook(_m, _inp, out):
            if self.st.get("on"):
                x = out[0] if isinstance(out, tuple) else out
                self.st[kind][i] = x[0, -1].float()

        return hook

    def _pre_attn(self, mod, a, kw, i):
        st, torch = self.st, self.torch
        if not st.get("on"):
            return
        H, KV, dh = self.H, self.KV, self.dh
        x = (kw["hidden_states"] if "hidden_states" in kw else a[0])[0]
        T = x.shape[0]
        cos, sin = st["rope"][0][0].float(), st["rope"][1][0].float()
        q = mod.q_proj(x[-1:]).float().view(1, H, dh).transpose(0, 1)
        k = mod.k_proj(x).float().view(T, KV, dh).transpose(0, 1)
        v = mod.v_proj(x).float().view(T, KV, dh).transpose(0, 1)  # [KV, T, dh]
        q = q * cos[-1:] + self.rot(q) * sin[-1:]
        k = k * cos + self.rot(k) * sin
        kk = k.repeat_interleave(H // KV, 0)
        sc = (q @ kk.transpose(-1, -2)) * getattr(mod, "scaling", dh**-0.5)  # [H, 1, T]
        if self.win:
            far = (T - 1 - torch.arange(T, device=x.device)) >= self.win
            sc = sc.masked_fill(far[None, None], float("-inf"))
        w = torch.softmax(sc, -1)[:, 0]  # [H, T]
        G = st["groups"]  # [n_groups, T] one-hot membership
        st["mass"][i] = (w @ G.T)  # [H, n_groups]
        # per-head value projected on each direction: (W_O^h)^T g -> r [H, dh]
        Wo = mod.o_proj.weight.float()  # [d, H*dh]
        for name, g in st["dirs"].items():
            r = (g @ Wo).view(H, dh)  # [H, dh]
            vr = torch.einsum("ktd,khd->kht", v, r.view(KV, H // KV, dh))  # [KV, H/KV, T]
            contrib = w * vr.reshape(H, T)  # [H, T]
            st["src"][name][i] = contrib @ G.T  # [H, n_groups]

    def run(self, ids, groups, dirs):
        """One forward over ids [1, T]; returns logits at the last position and the store.
        `groups` is a [n_groups, T] float tensor; `dirs` maps a name to a [d] direction in the
        residual basis with the final-norm weight folded in (divide by the final norm scale
        afterwards)."""
        torch, m = self.torch, self.model.model
        ar = torch.arange(ids.shape[1], device=ids.device)
        self.st = {"on": True, "groups": groups, "dirs": dirs, "resid": {}, "attn": {},
                   "mlp": {}, "mass": {}, "src": {k: {} for k in dirs}}  # fmt: skip
        with torch.no_grad():
            self.st["rope"] = m.rotary_emb(m.embed_tokens(ids), ar[None])
            h = m(input_ids=ids).last_hidden_state[0, -1]
            logits = self.model.lm_head(h).float()
        self.st["on"] = False
        return logits, self.st


def fold_norm(model, u):
    """Direction g and a function scale(resid_final) such that the final norm's linearised
    contribution of a component c onto u is (c . g) / scale."""
    import torch

    norm = model.model.norm
    w = norm.weight.float()
    if isinstance(norm, torch.nn.LayerNorm):
        g = w * u
        g = g - g.mean()
        return g, lambda r: r.std(unbiased=False) + norm.eps
    eps = getattr(norm, "variance_epsilon", getattr(norm, "eps", 1e-6))
    return w * u, lambda r: (r.pow(2).mean() + eps).sqrt()


def token_groups(offsets, spans: dict, n_prompt: int, T: int, file_span):
    """Position groups: each context segment, the target file part, the rest of the prompt
    template, and the generated prefix. Returns (names, [n, T] membership lists)."""
    names = [k for k in spans if k != "context"] + ["file", "template", "generated"]
    idx = {k: i for i, k in enumerate(names)}
    member = [[0.0] * T for _ in names]
    for j in range(T):
        if j >= n_prompt:
            g = "generated"
        else:
            a, b = offsets[j]
            g = "template"
            for k, (s0, s1) in spans.items():
                if k != "context" and a < s1 and b > s0:
                    g = k
                    break
            else:
                if file_span[0] <= a < file_span[1]:
                    g = "file"
        member[idx[g]][j] = 1.0
    return names, member


def run(args) -> None:  # noqa: C901
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

    from rg5 import models
    from rg5.rq1.attend import _name
    from rg5.rq1.locate import load_gens
    from rg5.rq1.replay import char_to_token
    from rg5.rq2.attention import RowSink, windows
    from rg5.rq2.editor import AttnEditor
    from rg5.rq3.prompts import anchor, with_context

    spec, rev = models.get(args.model), models.pinned_revision(args.model)
    cases = [json.loads(ln) for ln in args.cases.open() if ln.strip()]
    cases = [c for c in cases if c["model"] == spec.key]
    contexts = {}
    for p in args.contexts:
        for ln in p.open():
            r = json.loads(ln)
            if "segments" in r:
                contexts[r["target_id"]] = r["segments"]
    gens = {k: v for k, v in load_gens(args.gens).items() if v.get("model") == spec.key}
    conds = args.conditions.split(",") if args.conditions else list(ALL_CONDITIONS)

    items = []
    span = ("gen_key", "target_id", "part", "char_start", "char_end", "token_text")
    for n, c in enumerate(cases):  # case numbering as rq1 replay (within model, file order)
        items.append({"case": n, "role": "error", "reference": c.get("reference"),
                      "reference_id": c.get("reference_id"),
                      "track": c.get("track"), "error_class": c.get("error_class"),
                      **{k: c.get(k) for k in span}})  # fmt: skip
        if c.get("control"):
            cc = c["control"]
            items.append({"case": n, "role": "control", "reference": None, "track": c.get("track"),
                          "error_class": c.get("error_class"), **{k: cc.get(k) for k in span}})  # fmt: skip
    if args.shard:
        k, m = map(int, args.shard.split("/"))
        items = [it for j, it in enumerate(items) if j % m == k]
    items = items[: args.limit]

    tok = AutoTokenizer.from_pretrained(spec.hf_id, revision=rev)
    model = AutoModelForCausalLM.from_pretrained(
        spec.hf_id, revision=rev, dtype=torch.bfloat16, device_map="cuda",
        attn_implementation="sdpa",
    ).eval()  # fmt: skip
    model.requires_grad_(False)
    L = model.config.num_hidden_layers
    W_U = model.lm_head.weight
    norm, head = model.model.norm, model.lm_head
    lens = None
    if args.lens:
        lz = torch.load(args.lens / f"{spec.key}_lens.pt")
        lens = (lz["weight"].cuda(), lz["bias"].cuda())
    wins = windows(L)
    tag = f"{spec.key}" + (f"_{args.shard.replace('/', 'of')}" if args.shard else "")
    rows = RowSink(args.out / f"{tag}.jsonl", resume=True)
    done = rows.done("case", "role", "cond")
    reader = Reader(model)
    skipped: dict = {}

    def skip(why):
        skipped[why] = skipped.get(why, 0) + 1

    def encode(prompt, n_expected):
        enc = None
        for special in (True, False):  # same choice as replay.prompt_ids
            enc = tok(prompt, add_special_tokens=special, return_offsets_mapping=True)
            if n_expected is None or len(enc.input_ids) == n_expected:
                return enc, special
        return enc, True

    def first_token(prefix_ids, text):
        base = tok.decode(prefix_ids[-8:], skip_special_tokens=True)
        a = tok(base, add_special_tokens=False).input_ids
        b = tok(base + text, add_special_tokens=False).input_ids
        k = next((j for j in range(min(len(a), len(b))) if a[j] != b[j]), min(len(a), len(b)))
        return b[k] if k < len(b) else None

    def lens_gap(resid, ids_pair):
        """Per layer: logit-lens and tuned-lens log-prob of each id in ids_pair."""
        R = torch.stack([resid[i] for i in range(L)])  # [L, d]
        out = {}
        variants = {"logit": R}
        if lens is not None:
            Z = R.clone()
            Z[:-1] = R[:-1] + torch.einsum("lij,lj->li", lens[0], R[:-1]) + lens[1]
            variants["tuned"] = Z
        for nm, Z in variants.items():
            lp = torch.log_softmax(head(norm(Z.to(head.weight.dtype))).float(), -1)
            out[nm] = {str(t): [round(float(x), 3) for x in lp[:, t]] for t in ids_pair}
            out[nm + "_top1"] = [int(x) for x in lp.argmax(-1)]
        return out

    for it in items:
        if all((it["case"], it["role"], c) in done for c in conds):
            continue
        g = gens.get(it["gen_key"])
        segs = contexts.get(it["target_id"])
        if g is None or segs is None:
            skip("no_generation_or_context")
            continue
        src = g if it["part"] is None else g["parts"][it["part"]]
        gen_ids, prompt0 = src["token_ids"], src["prompt"]
        t = char_to_token(tok, gen_ids, it["char_start"])
        if t is None:
            skip("token_not_found")
            continue
        prefix, emitted = gen_ids[:t], gen_ids[t]
        enc0, special = encode(prompt0, src.get("prompt_tokens"))
        ref_id = None
        if it["role"] == "error" and it.get("reference_id") is not None:
            ref_id = it["reference_id"]  # given exactly (fix attribution: C's own token)
        elif it["role"] == "error" and it.get("reference"):
            ref_id = first_token(enc0.input_ids + prefix, it["reference"])
            if ref_id == emitted:
                ref_id = None
        u = (W_U[ref_id].float() - W_U[emitted].float()) if ref_id is not None \
            else (W_U[emitted].float() - W_U.float().mean(0))  # fmt: skip
        g_dir, scale_of = fold_norm(model, u)
        a0 = anchor(prompt0)
        none_resid = None
        my_conds = conds if it["role"] == "error" else [c for c in conds if c in CONTROL_CONDITIONS]
        base_gap = None
        my_conds = ["none"] + [c for c in my_conds if c != "none"]  # base first
        for cond in my_conds:
            if (it["case"], it["role"], cond) in done and cond != "none":
                continue
            prompt, spans = with_context(prompt0, segs, cond)
            enc = tok(prompt, add_special_tokens=special, return_offsets_mapping=True)
            ids_p = enc.input_ids
            if len(ids_p) + len(prefix) > args.max_len:
                skip(f"too_long:{cond}")
                continue
            # the "none" part must tokenise identically after the inserted block
            k0 = min(len(enc0.input_ids), 200)
            tail_ok = ids_p[-k0:] == enc0.input_ids[-k0:]
            ctx_len = spans["context"][1] - spans["context"][0] if spans else 0
            file_span = (a0 + ctx_len, len(prompt))
            ids = torch.tensor([ids_p + prefix], device="cuda")
            T = ids.shape[1]
            names, member = token_groups([tuple(o) for o in enc.offset_mapping], spans,
                                         len(ids_p), T, file_span)  # fmt: skip
            G = torch.tensor(member, device="cuda")
            logits, st = reader.run(ids, G, {"u": g_dir})
            sc = scale_of(st["resid"][L - 1])
            lp = torch.log_softmax(logits, -1)

            def rank(x):
                return int((lp > lp[x]).sum())

            gap = float(logits[ref_id] - logits[emitted]) if ref_id is not None else float(lp[emitted])
            if cond == "none":
                base_gap = gap
                none_resid = {i: st["resid"][i].clone() for i in range(L)}
            row = {"case": it["case"], "role": it["role"], "cond": cond, "gen_key": it["gen_key"],
                   "target_id": it["target_id"], "track": it["track"],
                   "error_class": it["error_class"], "token_index": t, "emitted": emitted,
                   "reference_id": ref_id, "n_prompt": len(ids_p), "tail_ok": tail_ok,
                   "lp_emitted": round(float(lp[emitted]), 4), "rank_emitted": rank(emitted),
                   "lp_reference": round(float(lp[ref_id]), 4) if ref_id is not None else None,
                   "rank_reference": rank(ref_id) if ref_id is not None else None,
                   "top1": int(lp.argmax()), "gap": round(gap, 4), "groups": names,
                   "dla_attn": [round(float(st["attn"][i] @ g_dir / sc), 4) for i in range(L)],
                   "dla_mlp": [round(float(st["mlp"][i] @ g_dir / sc), 4) for i in range(L)],
                   # per layer, per group: summed over heads (attribution, logits) and mean
                   # over heads (attention mass)
                   "src": [[round(float(x), 4) for x in (st["src"]["u"][i].sum(0) / sc)]
                           for i in range(L)],
                   "mass": [[round(float(x), 4) for x in st["mass"][i].mean(0)] for i in range(L)],
                   }  # fmt: skip
            # top heads by |contribution|, with their per-group split
            allh = torch.stack([st["src"]["u"][i] for i in range(L)]) / sc  # [L, H, n]
            tot = allh.sum(-1)
            top = torch.topk(tot.flatten().abs(), k=min(10, tot.numel())).indices.tolist()
            H = tot.shape[1]
            row["top_heads"] = [[i // H, i % H, round(float(tot.flatten()[i]), 4),
                                 [round(float(x), 4) for x in allh.flatten(0, 1)[i]]] for i in top]  # fmt: skip
            pair = [emitted] + ([ref_id] if ref_id is not None else [])
            row["lens"] = lens_gap(st["resid"], pair)
            moved = cond != "none" and base_gap is not None and (
                int(lp.argmax()) != emitted or gap - base_gap > args.fix_margin)
            row["moved"] = bool(moved)
            if moved and it["role"] == "error" and spans:
                row["knockout"] = knockout(model, AttnEditor, ids, enc, spans, wins, emitted,
                                           ref_id, base_gap, gap)  # fmt: skip
                if none_resid is not None:
                    row["patch_recovery"] = patch_curve(
                        model, DynamicCache, enc0.input_ids + prefix, st["resid"], emitted,
                        ref_id, base_gap, gap, L)  # fmt: skip
            if (it["case"], it["role"], cond) not in done:
                rows.append(row)
        print(f"{len(rows)} rows; case {it['case']} {it['role']}", flush=True)
    reader.remove()
    rows.close()
    print(json.dumps({"model": spec.key, "rows": len(rows), "skipped": skipped}))


def _metric(lg, emitted, ref_id):
    import torch

    if ref_id is not None:
        return float(lg[ref_id] - lg[emitted])
    return float(torch.log_softmax(lg, -1)[emitted])


def knockout(model, AttnEditor, ids, enc, spans, wins, emitted, ref_id, base, full) -> dict:
    """Share of the condition's change (full - base) that remains after removing attention
    from the decision position to a segment (all layers), and to the whole context per
    layer window; and whether the emitted token returns to top-1."""
    import torch

    span = full - base
    offs = [tuple(o) for o in enc.offset_mapping]

    def positions(s0, s1):
        return [j for j, (a, b) in enumerate(offs) if a < s1 and b > s0]

    ed = AttnEditor(model)
    out = {}
    try:
        _, err = ed.logits(ids, check=True)
        out["recompute_rel_err"] = round(err, 5)
        jobs = [(f"{k}@all", k, wins["all"]) for k in spans if k != "context"]
        jobs += [(f"context@{w}", "context", ls) for w, ls in wins.items()]
        for name, k, ls in jobs:
            idx = torch.tensor(positions(*spans[k]), device="cuda")
            lg = ed.logits(ids, ls, idx, 0.0)
            out[name] = {"remaining": round((_metric(lg, emitted, ref_id) - base) / span, 4)
                         if abs(span) > 1e-6 else None,
                         "emitted_top1": int(lg.argmax()) == emitted}  # fmt: skip
    finally:
        ed.remove()
    return out


def patch_curve(model, DynamicCache, ids_none, resid_cond, emitted, ref_id, base, full, L):
    """Write the condition's residual at the decision position into the "none" run, one
    layer at a time; recovered share of (full - base) per layer."""
    import torch

    span = full - base
    if abs(span) < 1e-6:
        return None
    st = {"patch": None}

    def hook(i):
        def h(_m, _inp, out):
            if st["patch"] is not None and st["patch"][0] == i:
                x = out[0] if isinstance(out, tuple) else out
                x = x.clone()
                x[0, -1] = st["patch"][1].to(x.dtype)
                return (x, *out[1:]) if isinstance(out, tuple) else x
            return None

        return h

    hooks = [layer.register_forward_hook(hook(i)) for i, layer in enumerate(model.model.layers)]
    try:
        cache = DynamicCache()
        with torch.no_grad():
            model.model(input_ids=torch.tensor([ids_none[:-1]], device="cuda"),
                        past_key_values=cache, use_cache=True)  # fmt: skip
        n = len(ids_none) - 1
        last = torch.tensor([[ids_none[-1]]], device="cuda")
        curve = []
        for i in range(L):
            st["patch"] = (i, resid_cond[i])
            with torch.no_grad():
                h = model.model(input_ids=last, past_key_values=cache, use_cache=True)
                lg = model.lm_head(h.last_hidden_state[0, -1]).float()
            cache.crop(n - cache.get_seq_length())
            curve.append(round((_metric(lg, emitted, ref_id) - base) / span, 4))
        st["patch"] = None
    finally:
        for h in hooks:
            h.remove()
    return curve


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m rg5.rq3.sametoken")
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("prep")
    a.add_argument("--cases", type=Path, required=True, help="rq1 cases_attn.jsonl")
    a.add_argument("--evals", type=Path, required=True)
    a.add_argument("--targets", type=Path, required=True)
    a.add_argument("--out", type=Path, required=True)
    r = sub.add_parser("run")
    r.add_argument("--model", required=True)
    r.add_argument("--cases", type=Path, required=True)
    r.add_argument("--contexts", type=Path, nargs="+", required=True)
    r.add_argument("--gens", type=Path, required=True)
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--lens", type=Path)
    r.add_argument("--conditions", help="comma list (default: all)")
    r.add_argument("--max-len", type=int, default=16_000)
    r.add_argument("--fix-margin", type=float, default=1.0)
    r.add_argument("--shard", help="k/m: every m-th item starting at k")
    r.add_argument("--limit", type=int)
    args = p.parse_args(argv)
    prep(args) if args.cmd == "prep" else run(args)


if __name__ == "__main__":
    main()
