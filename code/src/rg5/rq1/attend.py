"""RQ1 attention readout (added 2026-11-15): where does each failing token's decision look?

The DLA replay says how much late attention and late MLPs push the emitted token; it does
not say what attention reads. This pass computes, at every analysed decision position
(error and control tokens of rq1 cases), the attention pattern of every head in the last
third of the layers and reduces it to three masses:

- mass_emitted: attention on earlier occurrences of the emitted identifier (whole-word
  matches in the prompt, plus earlier generated positions with the same token id), i.e.
  the copy source of the token the model wrote;
- mass_correct: attention on prompt occurrences of the correct identifier, for wrong-name
  errors whose correct name is known (the original code's identifier at the aligned
  position, ``patching.aligned_name``); for controls the emitted token is the correct one;
- mass_prompt: attention on the prompt as a whole (vs the generated prefix).

Attention weights are recomputed from the captured attention input (q/k projections,
rotary embeddings, GQA, causal and sliding-window masks), because SDPA does not return
them. Fidelity: the recomputed pattern times V is checked against the captured o_proj
input at the same positions (max relative error over late layers, per sequence). Rows
above 2% are flagged (bf16 accumulation); a sequence above 10% is skipped and listed
(test 2026-11-15: one 6K-token Qwen prompt at 27%), and the run stops if more than 2% of
sequences are, which only a wrong rotary or mask produces.

    python -m rg5.rq1.attend prep --cases runs/rq1/test/cases.jsonl \
        --evals runs/study/evals/test.jsonl --targets study/targets_test.jsonl \
        --out runs/rq1/test/cases_attn.jsonl
    python -m rg5.rq1.attend run --model qwen25-coder-7b --cases runs/rq1/test/cases_attn.jsonl \
        --gens runs/study/generations --out runs/rq1/test/attn
"""

from __future__ import annotations

import argparse
import json
import re
import textwrap
from collections import defaultdict
from pathlib import Path

FLAG_REL_ERR = 0.02  # rows above this are flagged (excluded in a sensitivity analysis)
ABORT_REL_ERR = 0.10  # a wrong rotary/mask gives O(1) errors; bf16 noise stays ~1-2%


def _name(token_text: str) -> str | None:
    n = (token_text or "").strip().lstrip(".")
    return n if n.isidentifier() else None


def prep(args) -> None:
    """Add the correct identifier to wrong-name error cases (token track, failing tests)."""
    from rg5.rq1.patching import aligned_name

    targets = {}
    for ln in args.targets.open():
        t = json.loads(ln)
        targets[t["target_id"]] = t
    evals = {}
    for ln in args.evals.open():
        if ln.strip():
            e = json.loads(ln)
            evals[e["gen_key"]] = e
    n_ok = 0
    with args.out.open("w") as f:
        for ln in args.cases.open():
            c = json.loads(ln)
            correct = None
            ev = evals.get(c["gen_key"])
            if (c.get("track") == "token" and c.get("kind") != "syntax" and ev
                    and ev.get("generated") and _name(c.get("token_text"))):  # fmt: skip
                code = textwrap.dedent(ev["generated"])
                ref = textwrap.dedent(targets[c["target_id"]]["ground_truth"])
                try:
                    correct = aligned_name(code, ref, c["line_index"], c["token_text"])
                except (IndexError, SyntaxError, ValueError):
                    correct = None
            c["correct"] = correct
            n_ok += correct is not None
            f.write(json.dumps(c) + "\n")
    print(json.dumps({"cases_with_correct_name": n_ok}))


def occurrences(prompt: str, offsets: list[tuple[int, int]], name: str | None) -> list[int]:
    """Token positions where a whole-word occurrence of `name` starts in the prompt."""
    if not name:
        return []
    starts = [m.start() for m in re.finditer(r"(?<![\w])" + re.escape(name) + r"(?![\w])", prompt)]
    out, j = [], 0
    for s in starts:
        while j < len(offsets) and not (offsets[j][0] <= s < max(offsets[j][1], offsets[j][0] + 1)):
            j += 1
        if j < len(offsets):
            out.append(j)
    return out


def _rotate_half(x):
    import torch

    a, b = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2 :]
    return torch.cat((-b, a), -1)


def run(args) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from rg5 import models
    from rg5.rq1.locate import load_gens
    from rg5.rq1.replay import char_to_token

    spec, rev = models.get(args.model), models.pinned_revision(args.model)
    cases = [json.loads(ln) for ln in args.cases.open()]
    cases = [c for c in cases if c["model"] == spec.key][: args.limit]
    items = []
    span = ("gen_key", "part", "char_start", "char_end", "token_text")
    for n, c in enumerate(cases):  # same case numbering as replay (within model, file order)
        items.append({"case": n, "role": "error", "correct": c.get("correct"),
                      **{k: c[k] for k in span}})  # fmt: skip
        if c.get("control"):
            cc = c["control"]
            items.append({"case": n, "role": "control", "correct": _name(cc["token_text"]),
                          **{k: cc[k] for k in span}})  # fmt: skip
    gens = {k: v for k, v in load_gens(args.gens).items() if v.get("model") == spec.key}

    tok = AutoTokenizer.from_pretrained(spec.hf_id, revision=rev)
    model = AutoModelForCausalLM.from_pretrained(
        spec.hf_id, revision=rev, torch_dtype=torch.bfloat16, device_map="cuda",
        attn_implementation="sdpa",
    ).eval()  # fmt: skip
    model.requires_grad_(False)
    cfg = model.config
    L = cfg.num_hidden_layers
    late = list(range(L * 2 // 3, L))
    H, KV = cfg.num_attention_heads, getattr(cfg, "num_key_value_heads", cfg.num_attention_heads)
    dh = getattr(cfg, "head_dim", None) or cfg.hidden_size // H
    window = getattr(cfg, "sliding_window", None)
    if getattr(cfg, "use_sliding_window", True) is False:
        window = None  # Qwen2 declares a window but does not use it by default

    st: dict = {}  # per-sequence state read by the hooks

    def pre_attn(mod, a, kw, i):
        x = (kw["hidden_states"] if "hidden_states" in kw else a[0])[0]  # [T, d]
        Pt, n, T = st["Pt"], len(st["P"]), st["T"]
        cos, sin = st["rope"][0][0].float(), st["rope"][1][0].float()  # [T, dh]
        q = mod.q_proj(x[Pt]).float().view(n, H, dh).transpose(0, 1)
        k = mod.k_proj(x).float().view(T, KV, dh).transpose(0, 1)
        v = mod.v_proj(x).float().view(T, KV, dh).transpose(0, 1)
        q = q * cos[Pt] + _rotate_half(q) * sin[Pt]
        k = k * cos + _rotate_half(k) * sin
        k, v = k.repeat_interleave(H // KV, 0), v.repeat_interleave(H // KV, 0)
        scale = getattr(mod, "scaling", dh**-0.5)
        sc = ((q @ k.transpose(-1, -2)) * scale).masked_fill(st["mask"][None], float("-inf"))
        w = torch.softmax(sc, -1)  # [H, P, T]
        st["pats"][i] = w
        st["mine"][i] = (w @ v).transpose(0, 1).reshape(n, H * dh)

    def pre_o(_m, a, i):
        st["got"][i] = a[0][0, st["Pt"]].float()

    hooks = []
    for i in late:
        att = model.model.layers[i].self_attn
        hooks.append(att.register_forward_pre_hook(
            lambda m, a, kw, i=i: pre_attn(m, a, kw, i), with_kwargs=True))  # fmt: skip
        hooks.append(att.o_proj.register_forward_pre_hook(lambda m, a, i=i: pre_o(m, a, i)))

    by_seq = defaultdict(list)
    for it in items:
        by_seq[(it["gen_key"], it["part"])].append(it)
    args.out.mkdir(parents=True, exist_ok=True)
    rows, errs, bad = [], [], []
    for (gk, part), its in by_seq.items():
        g = gens[gk]
        src = g if part is None else g["parts"][part]
        prompt, gen_ids = src["prompt"], src["token_ids"]
        enc = None
        for special in (True, False):  # same choice as replay.prompt_ids
            enc = tok(prompt, add_special_tokens=special, return_offsets_mapping=True)
            if src.get("prompt_tokens") is None or len(enc.input_ids) == src["prompt_tokens"]:
                break
        ids_p, offs = enc.input_ids, [tuple(o) for o in enc.offset_mapping]
        tix = [char_to_token(tok, gen_ids, it["char_start"]) for it in its]
        keep = [(it, t) for it, t in zip(its, tix) if t is not None]
        if not keep:
            continue
        P = [len(ids_p) + t - 1 for _, t in keep]  # decision positions
        T = max(P) + 1
        ids = torch.tensor([(ids_p + gen_ids)[:T]], device="cuda")
        Pt = torch.tensor(P, device="cuda")
        ar = torch.arange(T, device="cuda")
        mask = ar[None, :] > Pt[:, None]  # [P, T] future positions
        if window:
            mask |= (Pt[:, None] - ar[None, :]) >= window
        st.clear()
        st.update(P=P, Pt=Pt, T=T, mask=mask, pats={}, mine={}, got={})
        with torch.no_grad():
            st["rope"] = model.model.rotary_emb(model.model.embed_tokens(ids), ar[None])
            model.model(input_ids=ids)
        pats = st["pats"]
        rel = max(float((st["mine"][i] - st["got"][i]).norm()
                        / st["got"][i].norm().clamp_min(1e-6)) for i in late)  # fmt: skip
        errs.append(rel)
        if rel > ABORT_REL_ERR:  # isolated sequence: skip it; systematic: stop
            bad.append(gk)
            print(f"skip {gk}: attention recomputation off by {rel:.3f}", flush=True)
            if len(bad) > max(5, 0.02 * len(by_seq)):
                raise SystemExit(f"{len(bad)} sequences off by >10%; check rotary/masks")
            continue
        all_ids = ids[0].tolist()
        for k, (it, t) in enumerate(keep):
            emitted = gen_ids[t]
            nm = _name(it["token_text"])
            src_pos = set(occurrences(prompt, offs, nm))
            src_pos |= {j for j in range(len(ids_p), P[k] + 1) if all_ids[j] == emitted}
            cor_pos = sorted(set(occurrences(prompt, offs, it["correct"])))
            sp = torch.tensor(sorted(src_pos), dtype=torch.long, device="cuda")
            cp = torch.tensor(cor_pos, dtype=torch.long, device="cuda")

            def masses(idx, k=k, pats=pats):
                return [[round(x, 4) for x in pats[i][:, k, idx].sum(-1).tolist()] for i in late]

            m_em = masses(sp)
            m_co = masses(cp) if len(cp) else None
            m_pr = masses(torch.arange(len(ids_p), device="cuda"))
            rows.append({
                "case": it["case"], "role": it["role"], "gen_key": gk, "part": part,
                "token_index": t, "token_text": it["token_text"], "correct": it["correct"],
                "n_emitted_pos": len(sp), "n_correct_pos": len(cp), "late_layers": late,
                "mass_emitted": m_em, "mass_correct": m_co, "mass_prompt": m_pr,
                "recompute_rel_err": round(rel, 5), "recompute_flag": rel > FLAG_REL_ERR,
            })  # fmt: skip
        print(
            f"{len(rows)} tokens ({len(errs)} sequences), max rel err {max(errs):.4f}", flush=True
        )
    for h in hooks:
        h.remove()

    with (args.out / f"{spec.key}.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(json.dumps({"model": spec.key, "tokens": len(rows), "sequences": len(errs),
                      "max_recompute_rel_err": round(max(errs, default=0), 5),
                      "flagged_rows": sum(r["recompute_flag"] for r in rows),
                      "skipped_sequences": bad}))  # fmt: skip


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m rg5.rq1.attend")
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("prep")
    a.add_argument("--cases", type=Path, required=True)
    a.add_argument("--evals", type=Path, required=True)
    a.add_argument("--targets", type=Path, required=True)
    a.add_argument("--out", type=Path, required=True)
    b = sub.add_parser("run")
    b.add_argument("--model", required=True)
    b.add_argument("--cases", type=Path, required=True)
    b.add_argument("--gens", type=Path, required=True)
    b.add_argument("--out", type=Path, required=True)
    b.add_argument("--limit", type=int)
    args = p.parse_args(argv)
    {"prep": prep, "run": run}[args.cmd](args)


if __name__ == "__main__":
    main()
