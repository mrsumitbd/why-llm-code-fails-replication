"""RQ2b counterfactual patching on the main study, down to single attention heads.

Extends the pilot design (rg5.rq1.patching) to the frozen test/dev cases:

- cases: wrong-identifier errors with a known correct name (rg5.rq1.attend prep fills
  `correct`, the original code's identifier at the aligned position);
- counterfactual (clean) prompt: the original prompt with the correct name's definition in
  the repository shown as a comment block right before the target (definition found in the
  repo checkout tar at its snapshot, $RG5_WORK/study/src/<owner__name>.tar);
- corrupted run: the original prompt; both runs teacher-force the same generated prefix;
- metric: logit(correct) - logit(wrong) at the decision position.

Per case with clean - corrupted > --min-effect:
1. recovery = (patched - corrupted) / (clean - corrupted) for the clean activation written
   into the corrupted run at the decision position, one site at a time: each block's
   residual output, attention output and MLP output (as in the pilot), and every single
   attention head (its slice of the o_proj input). The prefix is cached, so each patched
   run is a one-token forward.
2. hint knockout: in the clean run, attention from the decision position to the inserted
   block is removed in one layer window (thirds and all; rg5.rq2.editor) and the share of
   the clean improvement that remains is reported: where the hint is read.

    python -m rg5.rq2.patching build --cases $RG5_WORK/rq1/test/cases_attn.jsonl \
        --targets study/targets_test.jsonl --gens $RG5_WORK/study/generations \
        --src $RG5_WORK/study/src --out $RG5_WORK/rq2/test/patching/counterfactuals.jsonl
    python -m rg5.rq2.patching run --model qwen25-coder-7b \
        --cf $RG5_WORK/rq2/test/patching/counterfactuals.jsonl \
        --gens $RG5_WORK/study/generations --out $RG5_WORK/rq2/test/patching
"""

from __future__ import annotations

import argparse
import json
import re
import tarfile
import textwrap
from pathlib import Path

SNIPPET_LINES = 6
SKIP_PARTS = (".venv", "site-packages", "node_modules", ".git")


def read_tar_sources(tar_path: Path) -> list[tuple[str, list[str]]]:
    """(path relative to the repo root, lines) of every non-test .py file in a checkout tar.
    The tar's first path component is the repo directory and is dropped."""
    out = []
    with tarfile.open(tar_path) as tf:
        for mem in tf:
            if not mem.isfile() or not mem.name.endswith(".py"):
                continue
            parts = Path(mem.name).parts
            rel = "/".join(parts[1:]) if len(parts) > 1 else parts[0]
            if any(p in SKIP_PARTS for p in parts) or rel.startswith(("tests/", "test/")):
                continue
            f = tf.extractfile(mem)
            if f is None:
                continue
            out.append((rel, f.read().decode("utf-8", errors="replace").splitlines()))
    return sorted(out)


def find_definition(files: list[tuple[str, list[str]]], name: str) -> tuple[str, str] | None:
    """(relative path, snippet) where `name` is defined: def/class first, then assignment
    (same priority as rg5.rq1.patching.find_definition)."""
    e = re.escape(name)
    pats = [rf"^\s*(async\s+)?def\s+{e}\b", rf"^\s*class\s+{e}\b",
            rf"^\s*(self\.)?{e}\s*(:[^=]*)?=[^=]"]  # fmt: skip
    for pat in pats:
        rx = re.compile(pat)
        for rel, lines in files:
            for k, ln in enumerate(lines):
                if rx.match(ln):
                    return rel, textwrap.dedent("\n".join(lines[k : k + SNIPPET_LINES]))
    return None


def block_span(prompt: str, cf: str) -> tuple[int, int]:
    """Character span of the block inserted into `prompt` to make `cf`."""
    k = 0
    while k < len(prompt) and prompt[k] == cf[k]:
        k += 1
    return k, k + len(cf) - len(prompt)


def build(args) -> None:
    from rg5.exec.apptainer import repo_dirname
    from rg5.rq1.attend import _name
    from rg5.rq1.locate import load_gens
    from rg5.rq1.patching import counterfactual_prompt

    targets = {}
    for p in args.targets:
        for ln in p.open():
            if ln.strip():
                t = json.loads(ln)
                targets[t["target_id"]] = t
    cases = [json.loads(ln) for ln in args.cases.open() if ln.strip()]
    gens = load_gens(args.gens)
    cache: dict[str, list] = {}
    out, stats, case_no = [], {}, {}

    def skip(why):
        stats[why] = stats.get(why, 0) + 1

    for c in cases:
        n = case_no.get(c["model"], 0)  # case index within model, file order (as replay)
        case_no[c["model"]] = n + 1
        if not c.get("correct") or not _name(c.get("token_text")):
            continue
        t, g = targets.get(c["target_id"]), gens.get(c["gen_key"])
        if t is None or g is None:
            skip("missing_target_or_generation")
            continue
        repo = repo_dirname(t["repo"])
        if repo not in cache:
            tar = args.src / f"{repo}.tar"
            cache[repo] = read_tar_sources(tar) if tar.exists() else []
        found = find_definition(cache[repo], c["correct"])
        if found is None:
            skip("definition_not_found")
            continue
        src = g if c.get("part") is None else g["parts"][c["part"]]
        cf = counterfactual_prompt(src["prompt"], t, *found)
        if cf is None:
            skip("target_not_in_prompt")
            continue
        out.append({"case": n, "model": c["model"], "gen_key": c["gen_key"], "part": c.get("part"),
                    "repo": t["repo"], "char_start": c["char_start"], "wrong": c["token_text"],
                    "correct": c["correct"], "definition_file": found[0],
                    "correct_in_prompt": bool(re.search(rf"(?<!\w){re.escape(c['correct'])}(?!\w)",
                                                        src["prompt"])),
                    "block_span": block_span(src["prompt"], cf), "counterfactual_prompt": cf})  # fmt: skip
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
    by: dict[str, int] = {}
    for r in out:
        by[r["model"]] = by.get(r["model"], 0) + 1
    print(json.dumps({"counterfactuals": len(out), "by_model": by, "skipped": stats}))


def run(args) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

    from rg5 import models
    from rg5.rq1.locate import load_gens
    from rg5.rq1.replay import char_to_token, prompt_ids
    from rg5.rq2.attention import RowSink, windows
    from rg5.rq2.editor import AttnEditor

    spec, rev = models.get(args.model), models.pinned_revision(args.model)
    cfs = [json.loads(ln) for ln in args.cf.open() if ln.strip()]
    cfs = [r for r in cfs if r["model"] == spec.key][: args.limit]
    gens = {k: v for k, v in load_gens(args.gens).items() if v.get("model") == spec.key}
    tok = AutoTokenizer.from_pretrained(spec.hf_id, revision=rev)
    model = AutoModelForCausalLM.from_pretrained(
        spec.hf_id, revision=rev, dtype=torch.bfloat16, device_map="cuda",
        attn_implementation="sdpa",
    ).eval()  # fmt: skip
    model.requires_grad_(False)
    layers = model.model.layers
    L, H = len(layers), model.config.num_attention_heads
    dh = getattr(model.config, "head_dim", None) or model.config.hidden_size // H
    st: dict = {"save": False, "patch": None, "saved": {}}

    def out_hook(kind, i):
        def hook(_m, _inp, out):
            x = out[0] if isinstance(out, tuple) else out
            if st["save"]:
                st["saved"][(kind, i)] = x[0, -1].clone()
            elif st["patch"] and st["patch"][0] == (kind, i):
                x = x.clone()
                x[0, -1] = st["patch"][1]
                return (x, *out[1:]) if isinstance(out, tuple) else x
            return None

        return hook

    def z_hook(i):
        def hook(_m, a):
            x = a[0]
            if st["save"]:
                st["saved"][("z", i)] = x[0, -1].clone()
            elif st["patch"] and st["patch"][0][0] == "head" and st["patch"][0][1] == i:
                h = st["patch"][0][2]
                x = x.clone()
                x[0, -1, h * dh : (h + 1) * dh] = st["patch"][1]
                return (x, *a[1:])
            return None

        return hook

    hooks = []
    for i, layer in enumerate(layers):
        hooks.append(layer.register_forward_hook(out_hook("resid", i)))
        hooks.append(layer.self_attn.register_forward_hook(out_hook("attn", i)))
        hooks.append(layer.mlp.register_forward_hook(out_hook("mlp", i)))
        hooks.append(layer.self_attn.o_proj.register_forward_pre_hook(z_hook(i)))

    def prefix_cache(ids):
        """Cache over all but the last token; returns (cache, last-token tensor, length)."""
        cache = DynamicCache()
        with torch.no_grad():
            model.model(input_ids=torch.tensor([ids[:-1]], device="cuda"),
                        past_key_values=cache, use_cache=True)  # fmt: skip
        return cache, torch.tensor([[ids[-1]]], device="cuda"), len(ids) - 1

    def last_logits(cache, last, n):
        with torch.no_grad():
            h = model.model(input_ids=last, past_key_values=cache, use_cache=True).last_hidden_state
            lg = model.lm_head(h[0, -1]).float()
        cache.crop(n - cache.get_seq_length())  # negative = drop the appended token (old+new API)
        if cache.get_seq_length() != n:
            raise RuntimeError(f"cache length {cache.get_seq_length()} after crop, expected {n}")
        return lg

    def first_token(prefix_ids, name):
        base = tok.decode(prefix_ids[-8:], skip_special_tokens=True)
        a = tok(base, add_special_tokens=False).input_ids
        b = tok(base + name, add_special_tokens=False).input_ids
        k = next((j for j in range(min(len(a), len(b))) if a[j] != b[j]), min(len(a), len(b)))
        return b[k] if k < len(b) else None

    wins = windows(L)
    rows, skipped = RowSink(args.out / f"{spec.key}.jsonl"), {}

    def skip(why):
        skipped[why] = skipped.get(why, 0) + 1

    for r in cfs:
        g = gens.get(r["gen_key"])
        if g is None:
            skip("no_generation")
            continue
        src = g if r["part"] is None else g["parts"][r["part"]]
        gen_ids = src["token_ids"]
        t = char_to_token(tok, gen_ids, r["char_start"])
        if t is None:
            skip("token_not_found")
            continue
        prefix = gen_ids[:t]
        p_cor = prompt_ids(tok, src["prompt"], src.get("prompt_tokens"))
        p_cln = prompt_ids(tok, r["counterfactual_prompt"], None)
        if len(p_cln) + len(prefix) > args.max_len:
            skip("too_long")
            continue
        wrong_id, right_id = gen_ids[t], first_token(p_cor + prefix, r["correct"])
        if right_id is None or right_id == wrong_id:
            skip("correct_token_unresolved")
            continue
        c_cor, l_cor, n_cor = prefix_cache(p_cor + prefix)
        c_cln, l_cln, n_cln = prefix_cache(p_cln + prefix)
        st.update(save=False, patch=None)
        cor = last_logits(c_cor, l_cor, n_cor)
        st.update(save=True, saved={})
        cln = last_logits(c_cln, l_cln, n_cln)
        st["save"] = False
        saved = st["saved"]
        m_cor, m_cln = float(cor[right_id] - cor[wrong_id]), float(cln[right_id] - cln[wrong_id])
        row = {
            k: r[k] for k in ("case", "gen_key", "repo", "wrong", "correct", "correct_in_prompt")
        }
        row |= {"metric_corrupted": round(m_cor, 4), "metric_clean": round(m_cln, 4),
                "clean_top1_is_correct": int(cln.argmax()) == right_id,
                "corrupted_top1_is_wrong": int(cor.argmax()) == wrong_id}  # fmt: skip
        if m_cln - m_cor > args.min_effect:
            span = m_cln - m_cor

            def recovery(
                site,
                value,
                span=span,
                m_cor=m_cor,
                ri=right_id,
                wi=wrong_id,
                c=c_cor,
                last=l_cor,
                n=n_cor,
            ):
                st["patch"] = (site, value)
                lg = last_logits(c, last, n)
                st["patch"] = None
                return round((float(lg[ri] - lg[wi]) - m_cor) / span, 4)

            row["recovery"] = {kind: [recovery((kind, i), saved[(kind, i)]) for i in range(L)]
                               for kind in ("resid", "attn", "mlp")}  # fmt: skip
            row["recovery"]["head"] = [
                [recovery(("head", i, h), saved[("z", i)][h * dh : (h + 1) * dh]) for h in range(H)]
                for i in range(L)
            ]
            # hint knockout in the clean run (full forward, edited attention)
            enc = tok(
                r["counterfactual_prompt"], add_special_tokens=True, return_offsets_mapping=True
            )
            if len(enc.input_ids) == len(p_cln):
                s0, s1 = r["block_span"]
                blk = [j for j, (a, b) in enumerate(enc.offset_mapping) if a < s1 and b > s0]
                ids = torch.tensor([p_cln + prefix], device="cuda")
                ed = AttnEditor(model)
                try:
                    _, err = ed.logits(ids, check=True)
                    row["knockout_recompute_rel_err"] = round(err, 5)
                    idx = torch.tensor(blk, device="cuda")
                    row["hint_knockout_remaining"] = {}
                    for wname, ls in wins.items():
                        lg = ed.logits(ids, ls, idx, 0.0)
                        row["hint_knockout_remaining"][wname] = round(
                            (float(lg[right_id] - lg[wrong_id]) - m_cor) / span, 4
                        )
                finally:
                    ed.remove()
            else:
                skip("knockout_tokenization_mismatch")
        rows.append(row)
        del c_cor, c_cln
        print(f"{len(rows)}/{len(cfs)} clean-corrupted {m_cln - m_cor:+.2f}", flush=True)
    for hk in hooks:
        hk.remove()
    rows.close()
    print(json.dumps({"model": spec.key, "cases": len(rows), "skipped": skipped,
                      "counterfactual_helps": sum("recovery" in x for x in rows),
                      "clean_top1_correct": sum(x["clean_top1_is_correct"] for x in rows)}))  # fmt: skip


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m rg5.rq2.patching")
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--cases", type=Path, required=True, help="cases_attn.jsonl")
    b.add_argument("--targets", type=Path, nargs="+", required=True)
    b.add_argument("--gens", type=Path, required=True)
    b.add_argument("--src", type=Path, required=True, help="dir of <owner__name>.tar checkouts")
    b.add_argument("--out", type=Path, required=True)
    r = sub.add_parser("run")
    r.add_argument("--model", required=True)
    r.add_argument("--cf", type=Path, required=True)
    r.add_argument("--gens", type=Path, required=True)
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--max-len", type=int, default=12_000)
    r.add_argument("--min-effect", type=float, default=0.5, help="clean - corrupted, in logits")
    r.add_argument("--limit", type=int)
    args = p.parse_args(argv)
    build(args) if args.cmd == "build" else run(args)


if __name__ == "__main__":
    main()
