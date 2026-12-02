"""RQ4a: training-free repair at generation time with the RQ2c "attribute exists" direction.

RQ2c found that every model linearly represents, just before it writes an attribute name,
whether that attribute exists on the object (AUROC .87-.93), that removing the
representation changes nothing, and that pushing a wrong name's state toward "exists"
makes the model switch to a real member more often. This module turns that into repair
during greedy generation and runs the controls that make the claim mechanistic.

Directions are the cross-fitted difference-in-means directions of rg5.rq2.ablate
(`<model>_directions.npz`: per fold a unit direction d = mean(missing) - mean(existing) at
the probe layer, the training mean projection mu and the class gap). Folds are whole
repositories, so a target is always steered with the direction fitted on folds that do
not contain its repository (`repo_fold.json`, written by `folds`); repositories with no
labelled reads use the mean direction of all folds.

At every step the last position is run unedited. If the greedy next token starts an
attribute name (the text ends in `x.` and the token starts an identifier, or the token is
`.name`), the position is a decision point: the probe score z = (h.d - mu) / gap is read at
the probe layer, and when the arm's gate fires the position is re-run with the edit.
Arms (`--arm`):

- gated: shift h by -alpha * gap * d (toward "exists") when z > threshold (a1);
- ungated: the same shift at every decision point (a3);
- abliterate: project d out of every layer's output at every position, prompt included,
  no gate (a2, the published weight-orthogonalisation baseline);
- random_dir: gate as in `gated`, shift along a random unit direction (same norm);
- random_gate: shift as in `gated` at decision points chosen at random with probability
  `--fire-rate` (the gated arm's firing rate on dev);
- logprob_gate: shift as in `gated` when the greedy token's probability < `--threshold`.

Every decision point is recorded (`steer_events`): probe score, whether it fired, the
token before and after the edit, and their log-probabilities.

Used through rg5.generate (same prompts, ledger and class handling):

    python -m rg5.rq4.steer folds --model qwen25-coder-7b --attr $RG5_WORK/rq2/attrprobe \
        --dirs $RG5_WORK/rq2/ablate_v3
    python -m rg5.generate --model qwen25-coder-7b --targets study/targets_dev.jsonl \
        --out $RG5_WORK/rq4/generations --backend steer --condition rq4_gated_a2_t0 \
        --steer '{"arm": "gated", "alpha": 2, "threshold": 0, "dirs": "..."}'
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from rg5.rq4.members import base_before

ARMS = ("gated", "ungated", "abliterate", "random_dir", "random_gate", "logprob_gate",
        "detect", "static", "hint")
_IDENT_END = re.compile(r"[A-Za-z0-9_)\]]\.$")
_DOT_NAME = re.compile(r"^\.[A-Za-z_]")
_NAME_START = re.compile(r"^[A-Za-z_]")


def vocab_parts(tok) -> list[tuple[bool, str, str]]:
    """Per token id: (starts with '.', identifier part, rest) of its text."""
    out = []
    for i in range(len(tok)):
        s = tok.decode([i])
        dot = s.startswith(".")
        body = s[1:] if dot else s
        m = re.match(r"\w*", body)
        out.append((dot, m.group(0), body[m.end():]))
    return out


def vocab_raw(tok) -> list[tuple[str, str]]:
    """Per token id: (leading identifier part, rest) of its text, dots not stripped."""
    out = []
    for i in range(len(tok)):
        s = tok.decode([i])
        m = re.match(r"\w*", s)
        out.append((m.group(0), s[m.end():]))
    return out


def continue_member_token(lp, vraw, members: set, partial: str):
    """While a constrained name is being written: the best token that extends `partial` to a
    prefix of a real member, or ends the name (any non-identifier character, '.' and '('
    included) once `partial` is a real member. Greedy wins whenever it is allowed."""
    import torch

    prefixes = {x[:k] for x in members for k in range(1, len(x) + 1)}
    done_ok = partial in members
    ok = []
    for i, (ident, rest) in enumerate(vraw[: lp.shape[0]]):
        if not ident and not rest:
            continue
        name = partial + ident
        if rest:
            if (name in members) and not re.match(r"\w", rest) and (ident or done_ok):
                ok.append(i)
        elif name in prefixes:
            ok.append(i)
    if not ok:
        return None, True, partial
    idx = torch.tensor(ok, device=lp.device)
    best = int(idx[int(lp[idx].argmax())])
    ident, rest = vraw[best]
    return best, bool(rest), partial + ident


def in_string_or_comment(text: str) -> bool:
    """Rough check on the current line: inside a comment or an open string literal."""
    line = text.rsplit("\n", 1)[-1]
    return "#" in line or line.count('"') % 2 == 1 or line.count("'") % 2 == 1


def pick_member_token(lp, vocab, members: set, partial: str, lead_dot: bool):
    """Best token that keeps the attribute name a real member (static baseline).

    Returns (token id or None, name finished?, name written so far). With `lead_dot`, the
    token must start with '.' (tokenizers that merge the dot into the name)."""
    import torch

    prefixes = {x[:k] for x in members for k in range(1, len(x) + 1)}
    ok = []
    n_logits = lp.shape[0]  # the tokenizer can list more ids than the output layer has
    for i, (dot, ident, rest) in enumerate(vocab[:n_logits]):
        if dot != lead_dot or (not ident and not rest):
            continue
        name = partial + ident
        if rest:
            if name in members and not re.match(r"\w", rest):
                ok.append(i)
        elif name and name in prefixes:
            ok.append(i)
    if not ok:
        return None, True, partial
    idx = torch.tensor(ok, device=lp.device)
    best = int(idx[int(lp[idx].argmax())])
    dot, ident, rest = vocab[best]
    return best, bool(rest), partial + ident


def is_decision(text_before: str, next_token: str) -> bool:
    """Does `next_token` start an attribute name (`obj.<name>`), given the text before it?"""
    if _DOT_NAME.match(next_token):
        return bool(re.search(r"[A-Za-z0-9_)\]]$", text_before))
    return bool(_IDENT_END.search(text_before)) and bool(_NAME_START.match(next_token))


class Steerer:
    """Directions for one model; picks the held-out fold for a repository."""

    def __init__(self, dirs: Path, model: str, repo_fold: Path | None = None, seed: int = 0):
        import numpy as np

        z = np.load(dirs / f"{model}_directions.npz")
        self.layer = int(z["layer"])
        self.D, self.mu, self.gap = z["D"], z["mu"], z["gap"]
        self.R = z["R"]
        rf = repo_fold or dirs / f"{model}_repo_fold.json"
        self.repo_fold = json.loads(Path(rf).read_text()) if Path(rf).exists() else {}
        mean = self.D.mean(0)
        self.mean_d = mean / np.linalg.norm(mean)
        pz = dirs / f"{model}_probe.npz"  # rg5.rq4.tune: cross-fitted logistic probe
        if pz.exists():
            q = np.load(pz)
            self.W, self.B = q["W"], q["B"]
        else:
            self.W = self.B = None
        self.seed = seed

    def for_repo(self, repo: str):
        """(d, mu, gap, random direction) held out from `repo`'s fold."""
        import numpy as np

        f = self.repo_fold.get(repo)
        if f is None:
            d, mu, gap = self.mean_d, float(self.mu.mean()), float(self.gap.mean())
        else:
            d, mu, gap = self.D[f], float(self.mu[f]), float(self.gap[f])
        if self.W is None:
            w, b = None, None
        elif f is None:
            w, b = self.W.mean(0), float(self.B.mean())
        else:
            w, b = self.W[f], float(self.B[f])
        return np.asarray(d), mu, gap, np.asarray(self.R[0]), w, b


def item_of(t: dict) -> dict:
    """What the steering backend needs to know about a target."""
    keys = ("target_id", "repo", "file", "qualname", "kind", "skeleton")
    return {k: t[k] for k in keys}


_ENGINES: dict = {}


def make_generate(cfg: dict):
    """A generate function with rg5.generate's backend interface, steering per `cfg`.

    rg5.generate passes prompts and decodings only; the target of each prompt is set by
    the caller through `cfg["items"]` (item_of(target), in prompt order)."""

    def gen(spec, rev, prompts, decs, max_len, stop_ids=None):
        import random

        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

        arm = cfg["arm"]
        if arm not in ARMS:
            raise SystemExit(f"unknown arm {arm}")
        key = ("steer", spec.hf_id, rev)
        if key not in _ENGINES:
            tok = AutoTokenizer.from_pretrained(spec.hf_id, revision=rev)
            m = AutoModelForCausalLM.from_pretrained(
                spec.hf_id, revision=rev, dtype=torch.bfloat16, device_map="cuda",
                attn_implementation="sdpa").eval()  # fmt: skip
            m.requires_grad_(False)
            _ENGINES[key] = (tok, m, Steerer(Path(cfg["dirs"]), spec.key, seed=cfg.get("seed", 0)))
        tok, m, S = _ENGINES[key]
        st: dict = {"shift": None, "abl": None, "cap": None}

        def hook(i):
            def h(_m, _inp, out):
                x = out[0] if isinstance(out, tuple) else out
                if st["abl"] is not None:
                    d = st["abl"].to(x.dtype)
                    x = x - (x @ d)[..., None] * d
                if i == S.layer:
                    st["cap"] = x[0, -1].float()
                    if st["shift"] is not None:
                        x = x.clone()
                        x[0, -1] = (x[0, -1].float() + st["shift"]).to(x.dtype)
                return (x, *out[1:]) if isinstance(out, tuple) else x

            return h

        hooks = [b.register_forward_hook(hook(i)) for i, b in enumerate(m.model.layers)]
        rng = random.Random(cfg.get("seed", 0))
        stops = set(stop_ids or [tok.eos_token_id])
        items = cfg.get("items") or []
        needs_members = arm in ("static", "hint")
        if needs_members and "vocab" not in S.__dict__:
            S.vocab = vocab_parts(tok)
            S.vraw = vocab_raw(tok)
        try:
            for n, (p, d) in enumerate(zip(prompts, decs)):
                item = items[n] if n < len(items) else {}
                dv, mu, gap, rv, wv, bv = S.for_repo(item.get("repo", ""))
                gate_probe = cfg.get("gate", "probe") == "probe"
                if gate_probe and wv is None:
                    raise SystemExit("gate=probe needs <model>_probe.npz (rg5.rq4.tune)")
                wt = torch.tensor(wv, device="cuda", dtype=torch.float32) if gate_probe else None
                dt = torch.tensor(dv, device="cuda", dtype=torch.float32)
                rt = torch.tensor(rv, device="cuda", dtype=torch.float32)
                shift_dir = rt if arm == "random_dir" else dt
                shift = -float(cfg.get("alpha", 2.0)) * gap * shift_dir
                st["abl"] = dt if arm == "abliterate" else None
                res = None
                if needs_members and item.get("target_id"):
                    from rg5.rq4.members import Resolver

                    res = Resolver(Path(cfg["src"]), item)
                # as vLLM tokenizes (special tokens added), so a run that never edits
                # reproduces the vLLM greedy generation up to kernel numerics
                ids = tok(p, add_special_tokens=True).input_ids
                ids = ids[-(max_len - d["max_new_tokens"]) :]
                box: dict = {}

                def prefill(seq, box=box):
                    box["cache"] = DynamicCache()
                    with torch.no_grad():
                        if len(seq) > 1:
                            m.model(input_ids=torch.tensor([seq[:-1]], device="cuda"),
                                    past_key_values=box["cache"], use_cache=True)  # fmt: skip
                    return seq[-1], len(seq) - 1

                def step(tid, shift_vec=None, box=box):
                    st["shift"] = shift_vec
                    with torch.no_grad():
                        h = m.model(input_ids=torch.tensor([[tid]], device="cuda"),
                                    past_key_values=box["cache"], use_cache=True)  # fmt: skip
                        lp = torch.log_softmax(m.lm_head(h.last_hidden_state[0, -1]).float(), -1)
                    st["shift"] = None
                    return lp

                last, n_cache = prefill(ids)
                new, chosen, top, events = [], [], [], []
                stop_strs = d.get("stop") or []
                finish = "length"
                constrain = None  # static arm: (members, name written so far)
                hinted: set = set()
                budget = d["max_new_tokens"]
                while len(new) < budget:
                    lp = step(last)
                    cand = int(lp.argmax())
                    ctext = tok.decode([cand])
                    if constrain is not None:  # finishing a name restricted to real members
                        M, partial = constrain
                        c2, done_name, partial = continue_member_token(lp, S.vraw, M, partial)
                        if c2 is not None:
                            if c2 != cand and events:
                                events[-1]["changed_more"] = events[-1].get("changed_more", 0) + 1
                            cand, ctext = c2, tok.decode([c2])
                        constrain = None if done_name or c2 is None else (M, partial)
                    recent = tok.decode((ids + new)[-16:], skip_special_tokens=True)
                    if constrain is None and arm != "abliterate" and is_decision(recent, ctext):
                        z = float((st["cap"] @ dt - mu) / gap)
                        pr = float(torch.sigmoid(st["cap"] @ wt + bv)) if gate_probe else None
                        score = pr if gate_probe else z
                        p_top = float(lp[cand].exp())
                        if arm in ("gated", "random_dir", "hint", "detect"):
                            fire = score > cfg.get("threshold", 0.5)
                        elif arm in ("ungated", "static"):
                            fire = True
                        elif arm == "random_gate":
                            fire = rng.random() < cfg.get("fire_rate", 0.1)
                        else:  # logprob_gate
                            fire = p_top < cfg.get("threshold", 0.5)
                        ev = {"i": len(new), "z": round(z, 3), "p": round(p_top, 4),
                              "probe": None if pr is None else round(pr, 4),
                              "fired": fire, "token": ctext}  # fmt: skip
                        lead_dot = ctext.startswith(".")
                        obj = base_before(recent + ("." if lead_dot else ""))
                        M = None
                        if res is not None and obj is not None and fire \
                                and not in_string_or_comment(recent):
                            M = res.members(tok.decode(new, skip_special_tokens=True), obj)
                            ev |= {"object": obj, "resolved": M is not None}
                        if fire and arm in ("gated", "ungated", "random_dir", "random_gate", "logprob_gate"):
                            c = box["cache"]  # transformers 5: crop takes a negative count
                            c.crop(n_cache - c.get_seq_length())
                            if c.get_seq_length() != n_cache:
                                raise RuntimeError("cache length mismatch after crop")
                            lp2 = step(last, shift)
                            c2 = int(lp2.argmax())
                            ev |= {"edited": tok.decode([c2]), "changed": c2 != cand,
                                   "base_lp_after": round(float(lp2[cand]), 4)}  # fmt: skip
                            lp, cand = lp2, c2
                        elif fire and arm == "static" and M:
                            c2, done_name, partial = pick_member_token(lp, S.vocab, M, "", lead_dot)
                            if c2 is not None and c2 != cand:
                                ev |= {"edited": tok.decode([c2]), "changed": True}
                                cand = c2
                                constrain = None if done_name else (M, partial)
                            elif c2 is not None:
                                constrain = None if done_name else (M, partial)
                        elif fire and arm == "hint" and M and obj not in hinted \
                                and len(hinted) < cfg.get("max_hints", 5):
                            hinted.add(obj)
                            text = tok.decode(new, skip_special_tokens=True)
                            ls = text.rfind("\n") + 1
                            indent = re.match(r"[ \t]*", text[ls:]).group(0)
                            names = sorted(M, key=lambda x: (x.startswith("_"), x))
                            names = [x for x in names if not x.startswith("__")][: cfg.get("max_names", 40)]
                            text = text[:ls] + f"{indent}# {obj} has: {', '.join(names)}\n"
                            new = tok(text, add_special_tokens=False).input_ids
                            chosen, top = [None] * len(new), [None] * len(new)
                            ev |= {"hint": len(names)}
                            events.append(ev)
                            last, n_cache = prefill(ids + new)
                            budget = d["max_new_tokens"] + len(new)  # the hint is not charged
                            continue
                        events.append(ev)
                    n_cache += 1
                    v, i = lp.topk(5)
                    new.append(cand)
                    chosen.append(round(float(lp[cand]), 5))
                    top.append({str(k): round(x, 4) for k, x in zip(i.tolist(), v.tolist())})
                    if cand in stops:
                        finish = "stop"
                        break
                    if stop_strs and any(
                        s in tok.decode(new[-32:], skip_special_tokens=True) for s in stop_strs
                    ):
                        finish = "stop"
                        break
                    last = cand
                completion = tok.decode(new, skip_special_tokens=True)
                for s in stop_strs:
                    if s in completion:
                        completion = completion[: completion.index(s)]
                box.clear()
                yield {"prompt_tokens": len(ids), "completion": completion, "token_ids": new,
                       "token_logprobs": chosen, "top_logprobs": top, "finish_reason": finish,
                       "steer_events": events, "steer_layer": S.layer}  # fmt: skip
        finally:
            for h in hooks:
                h.remove()

    return gen


def folds(args) -> None:
    """repo -> fold of the cross-fitted directions (from the attrprobe metadata)."""
    import numpy as np

    z = np.load(args.dirs / f"{args.model}_directions.npz")
    meta = [json.loads(ln) for ln in (args.attr / f"{args.model}_attr.jsonl").open()]
    out: dict = {}
    for i, f in zip(z["index"], z["fold_of"], strict=True):
        repo = meta[int(i)]["repo"]
        if out.setdefault(repo, int(f)) != int(f):
            raise SystemExit(f"{repo} in two folds")
    path = args.dirs / f"{args.model}_repo_fold.json"
    path.write_text(json.dumps(out, indent=0, sort_keys=True))
    print(json.dumps({"model": args.model, "repos": len(out), "out": str(path)}))


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m rg5.rq4.steer")
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("folds")
    a.add_argument("--model", required=True)
    a.add_argument("--attr", type=Path, required=True)
    a.add_argument("--dirs", type=Path, required=True)
    args = p.parse_args(argv)
    {"folds": folds}[args.cmd](args)


if __name__ == "__main__":
    main()
