"""RQ5 case A: generations without repository context, so the model chooses its own imports.

In the file context the file's imports already fix the libraries (test: 127 of 4,688
generations write any import, none invents a package). Here every frozen target is
prompted with its skeleton only (signature, docstring; for classes the class skeleton),
the setting in which package hallucination is measured (Spracklen et al., USENIX Security
2025). Instruct models get the RQ1 chat prompt with no "Repository context" block and one
change to the instruction: the reply includes the imports the code needs, since without a
file nothing else provides them. StarCoder2 (base) continues the target's head left to
right (the FIM suffix would be empty), and may import inside the body.

Records match rg5.generate (gen_key ledger, token ids and logprobs for replay), with
condition "rq5_standalone".

    python -m rg5.rq5.standalone --model qwen25-coder-7b \
        --targets study/targets_dev.jsonl --out $RG5_WORK/rq5/generations
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

from rg5 import models
from rg5.generate import _vllm_generate, decoding, gen_key, load_ledger
from rg5.prompts import target_head, user_message

CONDITION = "rq5_standalone"
SYSTEM = (
    "You are completing a Python function or class from a real repository. "
    "Reply with the complete code of the target, including the imports it needs, "
    "in one ```python block."
)


def prompt_for(spec, tok, target: dict) -> str:
    if not spec.instruct:
        return target_head(target)
    msg = SYSTEM + "\n\n" + user_message(target["skeleton"])
    return tok.apply_chat_template(
        [{"role": "user", "content": msg}], tokenize=False, add_generation_prompt=True
    )


def base_stops(target: dict) -> list[str]:
    """Stop a base-model continuation where the target ends: the next definition at the
    target's own indentation (greedy, so the kept tokens are unchanged)."""
    ind = target.get("indent", "") or ""
    return [f"\n{ind}{w}" for w in ("def ", "async def ", "class ", "@", "if __name__")]


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m rg5.rq5.standalone")
    p.add_argument("--model", required=True)
    p.add_argument("--targets", type=Path, nargs="+", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--max-model-len", type=int, default=int(os.environ.get("RG5_MAX_MODEL_LEN", "8192")))
    p.add_argument("--limit", type=int)
    args = p.parse_args(argv)

    from transformers import AutoTokenizer

    spec = models.get(args.model)
    rev = models.pinned_revision(args.model)
    tok = AutoTokenizer.from_pretrained(spec.hf_id, revision=rev)
    out_dir = args.out / spec.key
    out_dir.mkdir(parents=True, exist_ok=True)
    done = load_ledger(out_dir)

    todo = []
    for path in args.targets:
        for ln in path.open():
            if not ln.strip():
                continue
            t = json.loads(ln)
            prompt = prompt_for(spec, tok, t)
            dec = decoding(t["granularity"])
            if not spec.instruct:
                dec = {**dec, "stop": base_stops(t)}
            key = gen_key(t["target_id"], spec.key, rev, CONDITION, prompt, dec)
            if key in done:
                continue
            n = len(tok(prompt, add_special_tokens=not spec.instruct).input_ids)
            cap = min(dec["max_new_tokens"], args.max_model_len - n)
            todo.append((t, prompt, dec, key, cap))
    if args.limit:
        todo = todo[: args.limit]
    print(f"{spec.key}: {len(done)} in ledger, {len(todo)} to generate", flush=True)
    if not todo:
        return

    shard = out_dir / f"{time.strftime('%Y%m%dT%H%M%S')}-{os.environ.get('SLURM_JOB_ID', 'local')}.jsonl"
    decs = [{**d, "max_new_tokens": cap} for _, _, d, _, cap in todo]
    t0 = time.monotonic()
    fmt = "chat" if spec.instruct else "completion"
    with shard.open("a") as f:
        for (t, prompt, dec, key, cap), res in zip(
            todo, _vllm_generate(spec, rev, [x[1] for x in todo], decs, args.max_model_len)
        ):
            rec = {
                "gen_key": key, "target_id": t["target_id"], "repo": t["repo"],
                "model": spec.key, "hf_id": spec.hf_id, "revision": rev, "condition": CONDITION,
                "decoding": dec, "max_new_tokens_effective": cap, "prompt_format": fmt,
                "backend": "vllm", "prompt": prompt, **res,
            }  # fmt: skip
            f.write(json.dumps(rec) + "\n")
            f.flush()
    print(f"wrote {len(todo)} generations to {shard} in {time.monotonic() - t0:.0f}s")


if __name__ == "__main__":
    main()
