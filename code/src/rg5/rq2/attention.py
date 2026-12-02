"""RQ2b causal test of RQ1's attention finding (2026-11-15).

RQ1 found that, at wrong-name errors, late attention puts little weight on the correct
name (peak 0.21 test / 0.14 dev) while matched controls put most of it on the name they
emit (0.66 / 0.63). That is a correlation. This module intervenes on it, in both
directions, at the decision position only (the position whose output predicts the token):

- knockout (controls of passing generations): the attention weights from the decision
  position to every earlier occurrence of the emitted name (prompt whole-word matches and
  earlier generated positions with the same token id) are set to 0 and the row is
  renormalised. If reading the name is what produces it, the emitted token's logit falls.
- steering (wrong-name errors whose correct name occurs in the prompt): the weights on the
  correct name's prompt occurrences are multiplied by a factor and the row renormalised.
  If not reading the name is what produced the error, logit(correct) - logit(wrong) rises.
- random baseline: the same intervention on as many random prompt positions (excluding
  the target occurrences), averaged over `--n-random` draws; an effect counts only beyond it.

Each intervention is applied to all heads of one layer window at a time (thirds of the
depth, and all layers), so the result also says which layers' attention carries it.

The modified attention output replaces the input of o_proj at the decision position: the
pattern is recomputed from q/k/v exactly as rg5.rq1.attend does (fidelity checked there,
and here: the unmodified recomputation is compared with the captured o_proj input).

    python -m rg5.rq2.attention run --model qwen25-coder-7b \
        --cases runs/rq1/test/cases_attn.jsonl --gens runs/study/generations \
        --out runs/rq2/test/attention
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

STEER_FACTORS = (2.0, 5.0, 10.0)
ABORT_REL_ERR = 0.10


class RowSink(list):
    """A list of result rows that is also written to `path` as it grows (JSON lines,
    flushed per row), so a job cut off by its time limit keeps what it computed."""

    def __init__(self, path: Path, resume: bool = False):
        """With `resume`, rows already in `path` are kept (loaded and appended to)."""
        super().__init__()
        path.parent.mkdir(parents=True, exist_ok=True)
        if resume and path.exists():
            with path.open() as f:
                super().extend(json.loads(ln) for ln in f if ln.strip())
        self.f = path.open("a" if resume else "w")

    def done(self, *keys: str) -> set:
        """Key tuples of the rows already present (for skipping finished items)."""
        return {tuple(r.get(k) for k in keys) for r in self}

    def append(self, row) -> None:
        super().append(row)
        self.f.write(json.dumps(row) + "\n")
        self.f.flush()

    def close(self) -> None:
        self.f.close()


def reweight(w, idx, factor):
    """Scale the attention weights at positions `idx` by `factor` and renormalise the row.

    `w` is [..., T] (numpy or torch); a factor of 0 is a knockout. A row whose remaining
    mass would be zero is returned unchanged (nothing left to renormalise).
    """
    out = w.clone() if hasattr(w, "clone") else w.copy()
    out[..., idx] = out[..., idx] * factor
    z = out.sum(-1)[..., None]
    pos = z > 0
    return out / (z + (z <= 0)) * pos + w * (~pos)


def windows(n_layers: int) -> dict[str, list[int]]:
    """Layer windows: thirds of the depth and all layers."""
    a, b = n_layers // 3, 2 * n_layers // 3
    return {"early": list(range(a)), "mid": list(range(a, b)),
            "late": list(range(b, n_layers)), "all": list(range(n_layers))}  # fmt: skip


def random_positions(n_prompt: int, exclude: set[int], k: int, rng: random.Random) -> list[int]:
    """k distinct prompt positions not in `exclude` (fewer if the prompt is too short).
    Position 0 (BOS / attention sink) is never drawn."""
    pool = [j for j in range(1, n_prompt) if j not in exclude]
    return sorted(rng.sample(pool, min(k, len(pool))))


def items_from_cases(cases: list[dict]) -> list[dict]:
    """One knockout item per control and one steering item per error with a known correct
    name, numbered like rq1.replay / rq1.attend (case index within model, file order)."""
    from rg5.rq1.attend import _name

    out = []
    span = ("gen_key", "part", "char_start", "char_end", "token_text")
    for n, c in enumerate(cases):
        if c.get("correct") and _name(c.get("token_text")):
            out.append({"case": n, "role": "error", "mode": "steer", "correct": c["correct"],
                        **{k: c[k] for k in span}})  # fmt: skip
        cc = c.get("control")
        if cc and _name(cc.get("token_text")):
            out.append({"case": n, "role": "control", "mode": "knockout",
                        "correct": _name(cc["token_text"]), **{k: cc[k] for k in span}})  # fmt: skip
    return out


def run(args) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from rg5 import models
    from rg5.rq1.attend import _name, _rotate_half, occurrences
    from rg5.rq1.locate import load_gens
    from rg5.rq1.replay import char_to_token

    spec, rev = models.get(args.model), models.pinned_revision(args.model)
    cases = [json.loads(ln) for ln in args.cases.open()]
    cases = [c for c in cases if c["model"] == spec.key]
    items = items_from_cases(cases)[: args.limit]
    gens = {k: v for k, v in load_gens(args.gens).items() if v.get("model") == spec.key}

    tok = AutoTokenizer.from_pretrained(spec.hf_id, revision=rev)
    model = AutoModelForCausalLM.from_pretrained(
        spec.hf_id, revision=rev, torch_dtype=torch.bfloat16, device_map="cuda",
        attn_implementation="sdpa",
    ).eval()  # fmt: skip
    model.requires_grad_(False)
    cfg = model.config
    L = cfg.num_hidden_layers
    H, KV = cfg.num_attention_heads, getattr(cfg, "num_key_value_heads", cfg.num_attention_heads)
    dh = getattr(cfg, "head_dim", None) or cfg.hidden_size // H
    win = getattr(cfg, "sliding_window", None)
    if getattr(cfg, "use_sliding_window", True) is False:
        win = None
    wins = windows(L)
    rng = random.Random(args.seed)

    # st["active"]: layers to intervene on; st["idx"]: key positions; st["factor"]
    st: dict = {}

    def pre_attn(mod, a, kw, i):
        if i not in st["active"] and not st.get("check"):
            return
        x = (kw["hidden_states"] if "hidden_states" in kw else a[0])[0]  # [T, d]
        T = x.shape[0]
        cos, sin = st["rope"][0][0].float(), st["rope"][1][0].float()
        q = mod.q_proj(x[-1:]).float().view(1, H, dh).transpose(0, 1)  # [H, 1, dh]
        k = mod.k_proj(x).float().view(T, KV, dh).transpose(0, 1)
        v = mod.v_proj(x).float().view(T, KV, dh).transpose(0, 1)
        q = q * cos[-1:] + _rotate_half(q) * sin[-1:]
        k = k * cos + _rotate_half(k) * sin
        k, v = k.repeat_interleave(H // KV, 0), v.repeat_interleave(H // KV, 0)
        sc = (q @ k.transpose(-1, -2)) * getattr(mod, "scaling", dh**-0.5)  # [H, 1, T]
        if win:
            far = (T - 1 - torch.arange(T, device=x.device)) >= win
            sc = sc.masked_fill(far[None, None], float("-inf"))
        w = torch.softmax(sc, -1)
        if i in st["active"]:
            w = reweight(w, st["idx"], st["factor"])
        st["z"][i] = (w @ v).transpose(0, 1).reshape(H * dh)

    def pre_o(_m, a, i):
        if i in st["z"]:
            x = a[0]
            if st.get("check"):
                st["got"][i] = x[0, -1].float()
                return None
            x = x.clone()
            x[0, -1] = st["z"][i].to(x.dtype)
            return (x, *a[1:])
        return None

    hooks = []
    for i, layer in enumerate(model.model.layers):
        att = layer.self_attn
        hooks.append(att.register_forward_pre_hook(
            lambda m, a, kw, i=i: pre_attn(m, a, kw, i), with_kwargs=True))  # fmt: skip
        hooks.append(att.o_proj.register_forward_pre_hook(lambda m, a, i=i: pre_o(m, a, i)))

    def logits(ids, active=(), idx=None, factor=1.0, check=False):
        st.update(active=set(active), idx=idx, factor=factor, z={}, got={}, check=check)
        with torch.no_grad():
            h = model.model(input_ids=ids).last_hidden_state[0, -1]
            return model.lm_head(h).float()

    def first_token(prefix_ids, name):
        base = tok.decode(prefix_ids[-8:], skip_special_tokens=True)
        a = tok(base, add_special_tokens=False).input_ids
        b = tok(base + name, add_special_tokens=False).input_ids
        k = next((j for j in range(min(len(a), len(b))) if a[j] != b[j]), min(len(a), len(b)))
        return b[k] if k < len(b) else None

    args.out.mkdir(parents=True, exist_ok=True)
    rows, skipped = RowSink(args.out / f"{spec.key}.jsonl", resume=args.resume), {}
    done = rows.done("case", "role")

    def skip(why):
        skipped[why] = skipped.get(why, 0) + 1

    for it in items:
        if (it["case"], it["role"]) in done:
            skip("already_done")
            continue
        g = gens.get(it["gen_key"])
        if g is None:
            skip("no_generation")
            continue
        src = g if it["part"] is None else g["parts"][it["part"]]
        prompt, gen_ids = src["prompt"], src["token_ids"]
        enc = None
        for special in (True, False):  # same choice as replay.prompt_ids
            enc = tok(prompt, add_special_tokens=special, return_offsets_mapping=True)
            if src.get("prompt_tokens") is None or len(enc.input_ids) == src["prompt_tokens"]:
                break
        ids_p, offs = enc.input_ids, [tuple(o) for o in enc.offset_mapping]
        t = char_to_token(tok, gen_ids, it["char_start"])
        if t is None:
            skip("token_not_found")
            continue
        seq = ids_p + gen_ids[:t]  # decision position = last
        if len(seq) > args.max_len:
            skip("too_long")
            continue
        emitted = gen_ids[t]
        if it["mode"] == "knockout":
            target = set(occurrences(prompt, offs, _name(it["token_text"])))
            target |= {j for j in range(len(ids_p), len(seq)) if seq[j] == emitted}
            good, bad = emitted, None
        else:
            target = set(occurrences(prompt, offs, it["correct"]))
            good, bad = first_token(seq, it["correct"]), emitted
            if good is None or good == bad:
                skip("correct_token_unresolved")
                continue
        if not target:
            skip("no_target_positions")
            continue
        ids = torch.tensor([seq], device="cuda")
        ar = torch.arange(len(seq), device="cuda")
        st["rope"] = model.model.rotary_emb(model.model.embed_tokens(ids), ar[None])

        base = logits(ids, active=(), check=True)
        st_check = {i: st["got"][i] for i in st["got"]}
        rel = max(float((st["z"][i] - st_check[i]).norm() / st_check[i].norm().clamp_min(1e-6))
                  for i in st_check)  # fmt: skip
        if rel > ABORT_REL_ERR:
            skip("recompute_error")
            continue

        def metric(lg, good=good, bad=bad):
            lp = torch.log_softmax(lg, -1)
            m = float(lp[good]) if bad is None else float(lg[good] - lg[bad])
            return m, int(lg.argmax()) == good

        m0, top0 = metric(base)
        tgt = torch.tensor(sorted(target), device="cuda")
        draws = [random_positions(len(ids_p), target, len(target), rng)
                 for _ in range(args.n_random)]  # fmt: skip
        factors = (0.0,) if it["mode"] == "knockout" else STEER_FACTORS
        eff = {}
        for wname, layers in wins.items():
            for f in factors:
                m, top = metric(logits(ids, layers, tgt, f))
                rnd = [metric(logits(ids, layers, torch.tensor(d, device="cuda"), f))[0]
                       for d in draws if d]  # fmt: skip
                eff[f"{wname}@{f:g}"] = {
                    "delta": round(m - m0, 4),
                    "top1_good": top,
                    "delta_random": round(sum(rnd) / len(rnd) - m0, 4) if rnd else None,
                }
        rows.append({
            "case": it["case"], "role": it["role"], "mode": it["mode"], "gen_key": it["gen_key"],
            "part": it["part"], "token_index": t, "token_text": it["token_text"],
            "correct": it["correct"], "n_target_pos": len(target),
            "metric": "logprob_emitted" if bad is None else "logit_correct_minus_wrong",
            "base": round(m0, 4), "base_top1_good": top0, "recompute_rel_err": round(rel, 5),
            "effects": eff,
        })  # fmt: skip
        print(f"{len(rows)}/{len(items)} {it['mode']} base {m0:+.2f}", flush=True)
    for h in hooks:
        h.remove()
    rows.close()
    print(json.dumps({"model": spec.key, "items": len(items), "rows": len(rows),
                      "skipped": skipped, "windows": {k: [v[0], v[-1]] for k, v in wins.items()}}))  # fmt: skip


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m rg5.rq2.attention")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--model", required=True)
    r.add_argument("--cases", type=Path, required=True, help="cases_attn.jsonl (rq1.attend prep)")
    r.add_argument("--gens", type=Path, required=True)
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--n-random", type=int, default=5)
    r.add_argument("--max-len", type=int, default=12_000)
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--limit", type=int)
    r.add_argument("--resume", action="store_true",
                   help="keep rows already in the output and skip their items")  # fmt: skip
    args = p.parse_args(argv)
    run(args)


if __name__ == "__main__":
    main()
