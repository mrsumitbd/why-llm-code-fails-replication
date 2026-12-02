"""RQ1 steps 2-3: replay generations (teacher forcing) and read the model at the error and
control tokens: logit lens, direct logit attribution per layer and per head, and the
residual stream at every layer (kept for probes and patching).

    python -m rg5.rq1.replay --model qwen25-coder-7b --cases runs/rq1/cases.jsonl \
        --gens runs/generations --out runs/rq1/replay

One forward pass per generation (per method part for StarCoder2 classes) over prompt +
generated tokens. The token analysed at character span [s, e) of the completion is the
first generated token whose text overlaps s; the model's decision for it is read at the
position before it. Fidelity: the replay's greedy choice is compared with the generated
token at every generated position (agreement rate) and at each analysed position.

Plain PyTorch forward hooks read the decoder blocks; smoke.py checked that this matches
transformers' hidden states and nnsight's capture for every model.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path


def char_to_token(tok, token_ids: list[int], char_start: int) -> int | None:
    """Index of the first generated token whose decoded text reaches past char_start."""
    prev = 0
    for i in range(len(token_ids)):
        n = len(tok.decode(token_ids[: i + 1], skip_special_tokens=True))
        if n > char_start >= prev:
            return i
        prev = n
    return None


def prompt_ids(tok, prompt: str, n_expected: int | None) -> list[int]:
    """Tokenize the prompt the way the generation run did (matching its token count)."""
    for special in (True, False):
        ids = tok(prompt, add_special_tokens=special).input_ids
        if n_expected is None or len(ids) == n_expected:
            return ids
    return tok(prompt, add_special_tokens=True).input_ids


class Capture:
    """Forward hooks that keep, at chosen positions, each block's residual output, the
    attention output, the MLP output and the per-head input of o_proj."""

    def __init__(self, model):
        self.model, self.pos, self.h = model, None, []
        self.store: dict = defaultdict(dict)
        layers = model.model.layers
        for i, layer in enumerate(layers):
            self.h.append(layer.register_forward_hook(self._out("resid", i)))
            self.h.append(layer.self_attn.register_forward_hook(self._out("attn", i)))
            self.h.append(layer.mlp.register_forward_hook(self._out("mlp", i)))
            self.h.append(layer.self_attn.o_proj.register_forward_pre_hook(self._pre("z", i)))

    def _take(self, x):
        x = x[0] if isinstance(x, tuple) else x
        return x[0, self.pos].float().cpu()

    def _out(self, name, i):
        def hook(_m, _inp, out):
            self.store[name][i] = self._take(out)

        return hook

    def _pre(self, name, i):
        def hook(_m, inp):
            self.store[name][i] = self._take(inp)

        return hook

    def remove(self):
        for h in self.h:
            h.remove()


def final_norm_linear(model, resid_final):
    """Linearize the final norm at the actual final residual of each analysed position:
    f(c, k) applies position k's norm scale (and centering, for LayerNorm) to c."""
    import torch

    norm = model.model.norm
    w = norm.weight.float().cpu()
    if isinstance(norm, torch.nn.LayerNorm):
        sd = resid_final.std(-1, unbiased=False) + norm.eps
        return lambda c, k: (c - c.mean()) * w / sd[k]
    eps = getattr(norm, "variance_epsilon", getattr(norm, "eps", 1e-6))
    rms = (resid_final.pow(2).mean(-1) + eps).sqrt()
    return lambda c, k: c * w / rms[k]


def analyse(model, cap, pos_tokens, logits_at, W_U, spec_layers):
    """Logit lens, DLA per layer/head for each analysed position."""
    import torch

    norm = model.model.norm
    out = []
    resid = torch.stack([cap.store["resid"][i] for i in range(spec_layers)], 1)  # [P, L, d]
    f = final_norm_linear(model, resid[:, -1])
    n_heads = model.config.num_attention_heads
    W_O = [model.model.layers[i].self_attn.o_proj.weight.float().cpu() for i in range(spec_layers)]
    W_U_mean = W_U.mean(0)
    for k, t in enumerate(pos_tokens):
        u = W_U[t] - W_U_mean  # centred unembedding direction of the analysed token
        lens = norm(resid[k].to(norm.weight.dtype).to(norm.weight.device)).float().cpu() @ W_U.T
        lp = torch.log_softmax(lens, -1)
        ranks = (lp > lp[:, t : t + 1]).sum(-1)
        top = lp.argmax(-1)
        attn = [float(f(cap.store["attn"][i][k], k) @ u) for i in range(spec_layers)]
        mlp = [float(f(cap.store["mlp"][i][k], k) @ u) for i in range(spec_layers)]
        heads = []
        for i in range(spec_layers):
            z = cap.store["z"][i][k].view(n_heads, -1)
            dh = z.shape[-1]
            for h in range(n_heads):
                c = W_O[i][:, h * dh : (h + 1) * dh] @ z[h]
                heads.append((float(f(c, k) @ u), i, h))
        heads.sort(key=lambda x: -abs(x[0]))
        fl = logits_at[k]
        out.append({
            "lens_logprob": [round(float(x), 4) for x in lp[:, t]],
            "lens_rank": [int(x) for x in ranks],
            "first_top1_layer": next((i for i, r in enumerate(ranks) if r == 0 and all(
                rr == 0 for rr in ranks[i:])), None),
            "dla_attn": [round(x, 4) for x in attn], "dla_mlp": [round(x, 4) for x in mlp],
            "top_heads": [[round(v, 4), i, h] for v, i, h in heads[:20]],
            "final_logprob": round(float(torch.log_softmax(fl, -1)[t]), 4),
            "final_top1": int(fl.argmax()), "replay_agrees": int(fl.argmax()) == t,
            "top_token_layers": [int(x) for x in top],
        })  # fmt: skip
    return out, resid


def main(argv: list[str] | None = None) -> None:
    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from rg5 import models
    from rg5.rq1.locate import load_gens

    p = argparse.ArgumentParser(prog="python -m rg5.rq1.replay")
    p.add_argument("--model", required=True)
    p.add_argument("--cases", type=Path, required=True)
    p.add_argument("--gens", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("runs/rq1/replay"))
    p.add_argument("--limit", type=int)
    args = p.parse_args(argv)

    spec, rev = models.get(args.model), models.pinned_revision(args.model)
    cases = [json.loads(ln) for ln in args.cases.open()]
    cases = [c for c in cases if c["model"] == spec.key][: args.limit]
    # one item per analysed token: the error, and its control
    items = []
    span = ("gen_key", "part", "char_start", "char_end", "token_text", "kind")
    for n, c in enumerate(cases):
        shared = {"case": n, "exception": c["exception"], "track": c.get("track", "token"),
                  "error_class": c.get("error_class")}  # fmt: skip
        items.append({**shared, "role": "error", **{k: c[k] for k in span}})
        if c.get("control"):
            items.append({**shared, "role": "control", **{k: c["control"][k] for k in span}})
    gens = {k: v for k, v in load_gens(args.gens).items() if v.get("model") == spec.key}
    missing = sorted({it["gen_key"] for it in items} - gens.keys())
    if missing:
        raise SystemExit(f"{len(missing)} generations not found under {args.gens}: {missing[:3]}")

    tok = AutoTokenizer.from_pretrained(spec.hf_id, revision=rev)
    model = AutoModelForCausalLM.from_pretrained(
        spec.hf_id, revision=rev, torch_dtype=torch.bfloat16, device_map="cuda",
        attn_implementation="sdpa",
    ).eval()  # fmt: skip
    model.requires_grad_(False)  # read-only analysis: no autograd graphs, less memory
    torch.use_deterministic_algorithms(True, warn_only=True)
    W_U = model.lm_head.weight.float().cpu()
    L = model.config.num_hidden_layers

    by_seq = defaultdict(list)
    for it in items:
        by_seq[(it["gen_key"], it["part"])].append(it)
    args.out.mkdir(parents=True, exist_ok=True)
    rows, vecs, agree = [], [], []
    for (gk, part), its in by_seq.items():
        g = gens[gk]
        src = g if part is None else g["parts"][part]
        ids_p = prompt_ids(tok, src["prompt"], src.get("prompt_tokens"))
        gen_ids = src["token_ids"]
        tix = [char_to_token(tok, gen_ids, it["char_start"]) for it in its]
        keep = [(it, t) for it, t in zip(its, tix) if t is not None]
        if not keep:
            continue
        P = [len(ids_p) + t - 1 for _, t in keep]
        cap = Capture(model)
        cap.pos = torch.tensor(P)
        ids = torch.tensor([ids_p + gen_ids], device="cuda")
        with torch.no_grad():
            h = model.model(input_ids=ids).last_hidden_state[0]
            gpos = torch.arange(len(ids_p) - 1, len(ids_p) + len(gen_ids) - 1, device="cuda")
            # chunked: a 128K vocabulary (Llama-3.1) x thousands of positions does not fit a
            # 20 GB slice in one go; only the argmax and the analysed rows are kept
            top, want = [], {t for _, t in keep}
            rows_at = {}
            for c0 in range(0, len(gpos), 512):
                lg = model.lm_head(h[gpos[c0 : c0 + 512]]).float()
                top.append(lg.argmax(-1).cpu())
                for t in want:
                    if c0 <= t < c0 + 512:
                        rows_at[t] = lg[t - c0].cpu()
                del lg
        cap.remove()
        a = (torch.cat(top) == torch.tensor(gen_ids)).float().mean().item()
        agree.append(a)
        logits_at = torch.stack([rows_at[t] for _, t in keep])
        with torch.no_grad():
            res, resid = analyse(model, cap, [gen_ids[t] for _, t in keep], logits_at, W_U, L)
        for k, ((it, t), r) in enumerate(zip(keep, res)):
            rows.append({**it, "token_index": t, "token_id": gen_ids[t],
                         "token": tok.decode([gen_ids[t]]), "seq_agreement": round(a, 4), **r})  # fmt: skip
            vecs.append(resid[k].to(torch.float16).numpy())
        print(f"{len(rows)} tokens analysed ({len(by_seq)} sequences)", flush=True)

    with (args.out / f"{spec.key}.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    np.save(args.out / f"{spec.key}_resid.npy", np.stack(vecs))
    print(json.dumps({"model": spec.key, "tokens": len(rows), "sequences": len(agree),
                      "mean_seq_agreement": round(sum(agree) / max(len(agree), 1), 4),
                      "analysed_agree": round(sum(r["replay_agrees"] for r in rows) / max(len(rows), 1), 4)}))  # fmt: skip


if __name__ == "__main__":
    main()
