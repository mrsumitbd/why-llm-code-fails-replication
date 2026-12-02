"""Generic code-embedding baseline for the early probe (2026-11-15, Sumit: "why wait for a
reviewer"). Embeds every evaluated generation's prompt with UniXcoder (microsoft/unixcoder-base,
a model outside the study), so the early hidden-state probe can be compared with what an
off-the-shelf code representation of the same prompt predicts.

UniXcoder reads at most 1,024 tokens; the prompt's last `--tail` tokens (the target's
signature and docstring and the code right before it) are cut into windows of 1,000, each
mean-pooled over the last hidden layer, and the window means are averaged and L2-normalised.

    python -m rg5.rq1.embed --evals $RG5_WORK/study/evals/testdev.jsonl \
        --gens $RG5_WORK/study/generations --out $RG5_WORK/rq1/early_study/unixcoder.npz
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

MODEL = "microsoft/unixcoder-base"
WINDOW = 1000


def windows(ids: list[int], tail: int, size: int = WINDOW) -> list[list[int]]:
    ids = ids[-tail:]
    return [ids[i : i + size] for i in range(0, len(ids), size)] or [[]]


def main(argv: list[str] | None = None) -> None:
    import numpy as np
    import torch
    from transformers import AutoModel, AutoTokenizer

    from rg5.rq1.locate import load_gens

    p = argparse.ArgumentParser(prog="python -m rg5.rq1.embed")
    p.add_argument("--evals", type=Path, required=True)
    p.add_argument("--gens", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--tail", type=int, default=4000)
    args = p.parse_args(argv)

    gens = load_gens(args.gens)
    keys = sorted(
        {json.loads(ln)["gen_key"] for ln in args.evals.open() if ln.strip()} & gens.keys()
    )
    tok = AutoTokenizer.from_pretrained(MODEL)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModel.from_pretrained(MODEL).to(dev).eval()
    cache: dict[str, np.ndarray] = {}
    vecs = []
    for n, gk in enumerate(keys):
        g = gens[gk]
        prompt = (g["parts"][0] if g.get("fim_per_method") else g)["prompt"]
        h = hashlib.sha1(prompt.encode()).hexdigest()
        if h not in cache:
            ids = tok(prompt, add_special_tokens=False).input_ids
            means = []
            for w in windows(ids, args.tail):
                x = torch.tensor([[tok.cls_token_id, *w, tok.sep_token_id]], device=dev)
                with torch.no_grad():
                    means.append(model(input_ids=x).last_hidden_state[0].mean(0).float().cpu())
            v = torch.stack(means).mean(0)
            cache[h] = (v / v.norm().clamp_min(1e-6)).numpy()
        vecs.append(cache[h])
        if n % 500 == 0:
            print(f"{n}/{len(keys)} ({len(cache)} unique prompts)", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, gen_keys=np.array(keys), X=np.stack(vecs))
    print(
        json.dumps(
            {"generations": len(keys), "unique_prompts": len(cache), "dim": int(vecs[0].shape[0])}
        )
    )


if __name__ == "__main__":
    main()
