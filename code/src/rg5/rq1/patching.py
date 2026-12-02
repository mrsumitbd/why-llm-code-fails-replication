"""RQ1 activation patching with counterfactual prompts (wrong-name errors).

For a wrong-name error whose correct name is known (the original code uses a different
identifier at the aligned position, e.g. `close` where the repo has `shutdown`), build a
counterfactual prompt that also shows where the correct name is defined in the repository,
as a comment block right before the target. Then, with the same generated prefix up to the
error token (teacher forcing):

- corrupted run: the original prompt (the model wrote the wrong name);
- clean run: the counterfactual prompt;
- metric: logit(correct) - logit(wrong) at the decision position (first token of each);
- patching: the clean run's activation at the decision position (residual stream after each
  block, and each block's attention and MLP outputs) is written into the corrupted run, one
  site at a time; recovery = (patched - corrupted) / (clean - corrupted).

Only cases where the counterfactual moves the metric towards the correct name are
analysed (reported with the count). The question: at which layers does information about
the right name, once present in the context, change the decision?

    python -m rg5.rq1.patching build --cases pilot/rq1/cases.jsonl --evals pilot/evaluations.jsonl.gz \
        --targets pilot/targets.jsonl.gz --gens pilot/generations --src data/pilot/src \
        --out pilot/rq1/patching/counterfactuals.jsonl
    python -m rg5.rq1.patching run --model qwen25-coder-7b \
        --cf pilot/rq1/patching/counterfactuals.jsonl --gens pilot/generations --out runs/rq1/patching
"""

from __future__ import annotations

import argparse
import difflib
import gzip
import json
import re
import textwrap
from pathlib import Path

SNIPPET_LINES = 6


def _rows(p: Path) -> list[dict]:
    op = gzip.open if p.suffix == ".gz" else open
    with op(p, "rt") as f:
        return [json.loads(ln) for ln in f if ln.strip()]


def aligned_name(code: str, reference: str, line_index: int, token_text: str) -> str | None:
    """The identifier the original code has where the generation has `token_text`."""
    from rg5.rq1.locate import code_tokens

    a, b = code_tokens(code), code_tokens(reference)
    lines = code.splitlines()
    i = next((k for k, t in enumerate(a) if t[1] == line_index
              and lines[t[1]][t[2]:t[3]] == token_text), None)  # fmt: skip
    if i is None:
        return None
    sm = difflib.SequenceMatcher(None, [t[0] for t in a], [t[0] for t in b], autojunk=False)
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if i1 <= i < i2 and tag == "replace" and i2 - i1 == j2 - j1:
            name = b[j1 + i - i1][0]
            return name if name.isidentifier() and name != token_text else None
    return None


def find_definition(src_root: Path, name: str, skip_file: str | None) -> tuple[str, str] | None:
    """(relative path, snippet) of where `name` is defined in the repository: a def/class
    of that name, or an assignment to it (self.name = / name =)."""
    pats = [rf"^\s*(async\s+)?def\s+{re.escape(name)}\b", rf"^\s*class\s+{re.escape(name)}\b",
            rf"^\s*(self\.)?{re.escape(name)}\s*(:[^=]*)?=[^=]"]  # fmt: skip
    files = sorted(
        p
        for p in src_root.rglob("*.py")
        if ".venv" not in p.parts and "site-packages" not in p.parts
    )
    for pat in pats:
        rx = re.compile(pat)
        for f in files:
            rel = str(f.relative_to(src_root))
            if rel.startswith(("tests/", "test/")) or rel == skip_file:
                continue
            try:
                lines = f.read_text(errors="replace").splitlines()
            except OSError:
                continue
            for k, ln in enumerate(lines):
                if rx.match(ln):
                    return rel, textwrap.dedent("\n".join(lines[k : k + SNIPPET_LINES]))
    return None


def counterfactual_prompt(prompt: str, target: dict, rel: str, snippet: str) -> str | None:
    """Insert the definition as a comment block right before the target's first line."""
    first = next((ln for ln in target["skeleton"].splitlines() if ln.strip()), None)
    if not first:
        return None
    k = prompt.find(first.strip())
    if k < 0:
        return None
    line_start = prompt.rfind("\n", 0, k) + 1
    indent = prompt[line_start:k]
    if indent.strip():
        return None
    block = f"{indent}# Related code from {rel}:\n" + "".join(
        f"{indent}# {ln}\n" for ln in snippet.splitlines()
    )
    return prompt[:line_start] + block + prompt[line_start:]


def build(args) -> None:
    from rg5.exec.apptainer import repo_dirname
    from rg5.rq1.locate import load_gens

    targets = {t["target_id"]: t for t in _rows(args.targets)}
    evals = {e["gen_key"]: e for e in _rows(args.evals)}
    gens = load_gens(args.gens)
    out, stats = [], {}

    def skip(why):
        stats[why] = stats.get(why, 0) + 1

    for n, c in enumerate(_rows(args.cases)):
        if c.get("track") != "token" or c.get("error_class") != "name":
            continue
        t, ev, g = targets[c["target_id"]], evals[c["gen_key"]], gens[c["gen_key"]]
        code = textwrap.dedent(ev["generated"])
        right = aligned_name(
            code, textwrap.dedent(t["ground_truth"]), c["line_index"], c["token_text"]
        )
        if right is None:
            skip("no_aligned_correct_name")
            continue
        src = g if c.get("part") is None else g["parts"][c["part"]]
        name_dir = repo_dirname(t["repo"])
        found = find_definition(args.src / name_dir, right, None)
        if found is None:
            skip("definition_not_found")
            continue
        cf = counterfactual_prompt(src["prompt"], t, *found)
        if cf is None:
            skip("target_not_in_prompt")
            continue
        out.append({"case_index": n, "model": c["model"], "gen_key": c["gen_key"], "part": c.get("part"),
                    "char_start": c["char_start"], "wrong": c["token_text"], "correct": right,
                    "definition_file": found[0], "correct_in_prompt": bool(
                        re.search(rf"\b{re.escape(right)}\b", src["prompt"])),
                    "counterfactual_prompt": cf})  # fmt: skip
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
    by = {}
    for r in out:
        by[r["model"]] = by.get(r["model"], 0) + 1
    print(f"{len(out)} counterfactuals {by}; skipped {stats}")


# ----------------------------------------------------------------------------- run


def run(args) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from rg5 import models
    from rg5.rq1.locate import load_gens
    from rg5.rq1.replay import char_to_token, prompt_ids

    spec, rev = models.get(args.model), models.pinned_revision(args.model)
    cfs = [r for r in _rows(args.cf) if r["model"] == spec.key]
    gens = {k: v for k, v in load_gens(args.gens).items() if v.get("model") == spec.key}
    tok = AutoTokenizer.from_pretrained(spec.hf_id, revision=rev)
    model = AutoModelForCausalLM.from_pretrained(
        spec.hf_id, revision=rev, torch_dtype=torch.bfloat16, device_map="cuda",
        attn_implementation="sdpa",
    ).eval()  # fmt: skip
    model.requires_grad_(False)
    layers = model.model.layers
    sites = [("resid", i) for i in range(len(layers))] + [("attn", i) for i in range(len(layers))] + [
        ("mlp", i) for i in range(len(layers))]  # fmt: skip

    def module(kind, i):
        return {"resid": layers[i], "attn": layers[i].self_attn, "mlp": layers[i].mlp}[kind]

    def forward(ids, save=None, patch=None):
        """Logits at the last position; optionally save or overwrite one site's output there."""
        hooks, saved = [], {}
        for kind, i in sites if save else ([patch[0]] if patch else []):

            def hook(_m, _inp, out, key=(kind, i)):
                x = out[0] if isinstance(out, tuple) else out
                if save:
                    saved[key] = x[0, -1].clone()
                    return None
                x = x.clone()
                x[0, -1] = patch[1]
                return (x, *out[1:]) if isinstance(out, tuple) else x

            hooks.append(module(kind, i).register_forward_hook(hook))
        with torch.no_grad():
            h = model.model(input_ids=torch.tensor([ids], device="cuda")).last_hidden_state[0, -1]
            logits = model.lm_head(h).float()
        for hk in hooks:
            hk.remove()
        return logits, saved

    def first_token(prefix_ids, name):
        """First token of `name` written right after `prefix_ids` (tokenizer-consistent)."""
        base = tok.decode(prefix_ids[-8:], skip_special_tokens=True)
        a = tok(base, add_special_tokens=False).input_ids
        b = tok(base + name, add_special_tokens=False).input_ids
        k = next((j for j in range(min(len(a), len(b))) if a[j] != b[j]), min(len(a), len(b)))
        return b[k] if k < len(b) else None

    rows = []
    for r in cfs:
        g = gens[r["gen_key"]]
        src = g if r["part"] is None else g["parts"][r["part"]]
        gen_ids = src["token_ids"]
        t = char_to_token(tok, gen_ids, r["char_start"])
        if t is None:
            continue
        prefix = gen_ids[:t]
        p_cor = prompt_ids(tok, src["prompt"], src.get("prompt_tokens"))
        p_cln = prompt_ids(tok, r["counterfactual_prompt"], None)
        if len(p_cln) + len(prefix) > args.max_len:
            continue
        wrong_id = gen_ids[t]
        right_id = first_token(p_cor + prefix, r["correct"])
        if right_id is None or right_id == wrong_id:
            continue
        cor, _ = forward(p_cor + prefix)
        cln, saved = forward(p_cln + prefix, save=True)
        m_cor = float(cor[right_id] - cor[wrong_id])
        m_cln = float(cln[right_id] - cln[wrong_id])
        row = {k: r[k] for k in ("case_index", "gen_key", "wrong", "correct", "correct_in_prompt")}
        row |= {"metric_corrupted": round(m_cor, 4), "metric_clean": round(m_cln, 4),
                "clean_top1_is_correct": int(cln.argmax()) == right_id,
                "corrupted_top1_is_wrong": int(cor.argmax()) == wrong_id}  # fmt: skip
        if m_cln - m_cor > args.min_effect:
            rec = {}
            for kind, i in sites:
                pl, _ = forward(p_cor + prefix, patch=((kind, i), saved[(kind, i)]))
                rec.setdefault(kind, []).append(
                    round((float(pl[right_id] - pl[wrong_id]) - m_cor) / (m_cln - m_cor), 4)
                )
            row["recovery"] = rec
        rows.append(row)
        print(f"{len(rows)}/{len(cfs)} clean-corrupted {m_cln - m_cor:+.2f}", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / f"{spec.key}.jsonl").open("w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    n_eff = sum("recovery" in r for r in rows)
    print(json.dumps({"model": spec.key, "cases": len(rows), "counterfactual_helps": n_eff,
                      "clean_top1_correct": sum(r["clean_top1_is_correct"] for r in rows)}))  # fmt: skip


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m rg5.rq1.patching")
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--cases", type=Path, required=True)
    b.add_argument("--evals", type=Path, required=True)
    b.add_argument("--targets", type=Path, required=True)
    b.add_argument("--gens", type=Path, required=True)
    b.add_argument("--src", type=Path, required=True, help="dir of repo checkouts (owner__name)")
    b.add_argument("--out", type=Path, default=Path("pilot/rq1/patching/counterfactuals.jsonl"))
    r = sub.add_parser("run")
    r.add_argument("--model", required=True)
    r.add_argument("--cf", type=Path, required=True)
    r.add_argument("--gens", type=Path, required=True)
    r.add_argument("--out", type=Path, default=Path("runs/rq1/patching"))
    r.add_argument("--max-len", type=int, default=12_000)
    r.add_argument("--min-effect", type=float, default=0.5, help="clean - corrupted, in logits")
    args = p.parse_args(argv)
    build(args) if args.cmd == "build" else run(args)


if __name__ == "__main__":
    main()
