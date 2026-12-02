"""Attention editing at the last position of a sequence (shared by RQ2 interventions).

The attention pattern of the last query is recomputed from q/k/v (rotary, GQA, sliding
window), as rg5.rq1.attend does, its weights at chosen key positions are rescaled and the
row renormalised (rg5.rq2.attention.reweight), and the result replaces the input of o_proj
at that position, in chosen layers only. `check=True` runs unedited and returns the
recomputation error against the captured o_proj input (fidelity).
"""

from __future__ import annotations


class AttnEditor:
    def __init__(self, model):
        import torch

        from rg5.rq1.attend import _rotate_half

        self.model, self.torch, self._rot = model, torch, _rotate_half
        cfg = model.config
        self.H = cfg.num_attention_heads
        self.KV = getattr(cfg, "num_key_value_heads", self.H)
        self.dh = getattr(cfg, "head_dim", None) or cfg.hidden_size // self.H
        self.win = getattr(cfg, "sliding_window", None)
        if getattr(cfg, "use_sliding_window", True) is False:
            self.win = None
        self.st: dict = {"active": set(), "check": False, "z": {}, "got": {}}
        self.hooks = []
        for i, layer in enumerate(model.model.layers):
            att = layer.self_attn
            self.hooks.append(att.register_forward_pre_hook(
                lambda m, a, kw, i=i: self._pre_attn(m, a, kw, i), with_kwargs=True))  # fmt: skip
            self.hooks.append(att.o_proj.register_forward_pre_hook(
                lambda m, a, i=i: self._pre_o(a, i)))  # fmt: skip

    def remove(self):
        for h in self.hooks:
            h.remove()

    def _pre_attn(self, mod, a, kw, i):
        st, torch = self.st, self.torch
        if i not in st["active"] and not st["check"]:
            return
        H, KV, dh = self.H, self.KV, self.dh
        x = (kw["hidden_states"] if "hidden_states" in kw else a[0])[0]
        T = x.shape[0]
        cos, sin = st["rope"][0][0].float(), st["rope"][1][0].float()
        q = mod.q_proj(x[-1:]).float().view(1, H, dh).transpose(0, 1)
        k = mod.k_proj(x).float().view(T, KV, dh).transpose(0, 1)
        v = mod.v_proj(x).float().view(T, KV, dh).transpose(0, 1)
        q = q * cos[-1:] + self._rot(q) * sin[-1:]
        k = k * cos + self._rot(k) * sin
        k, v = k.repeat_interleave(H // KV, 0), v.repeat_interleave(H // KV, 0)
        sc = (q @ k.transpose(-1, -2)) * getattr(mod, "scaling", dh**-0.5)
        if self.win:
            far = (T - 1 - torch.arange(T, device=x.device)) >= self.win
            sc = sc.masked_fill(far[None, None], float("-inf"))
        w = torch.softmax(sc, -1)
        if i in st["active"]:
            from rg5.rq2.attention import reweight

            w = reweight(w, st["idx"], st["factor"])
        st["z"][i] = (w @ v).transpose(0, 1).reshape(H * dh)

    def _pre_o(self, a, i):
        st = self.st
        if i not in st["z"]:
            return None
        x = a[0]
        if st["check"]:
            st["got"][i] = x[0, -1].float()
            return None
        x = x.clone()
        x[0, -1] = st["z"][i].to(x.dtype)
        return (x, *a[1:])

    def logits(self, ids, active=(), idx=None, factor=1.0, check=False):
        """Logits at the last position of `ids` ([1, T] tensor) with the edit applied."""
        torch, m = self.torch, self.model.model
        ar = torch.arange(ids.shape[1], device=ids.device)
        with torch.no_grad():
            self.st.update(active=set(active), idx=idx, factor=factor, z={}, got={}, check=check,
                           rope=m.rotary_emb(m.embed_tokens(ids), ar[None]))  # fmt: skip
            h = m(input_ids=ids).last_hidden_state[0, -1]
            out = self.model.lm_head(h).float()
        if check:
            errs = [float((self.st["z"][i] - g).norm() / g.norm().clamp_min(1e-6))
                    for i, g in self.st["got"].items()]  # fmt: skip
            return out, max(errs, default=0.0)
        return out
