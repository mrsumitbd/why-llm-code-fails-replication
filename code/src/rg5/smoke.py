"""GPU smoke test for one study model: load offline, greedy-generate, capture activations.

    python -m rg5.smoke --model qwen25-coder-7b --out runs/smoke

Checks, per model:
1. the pinned weights load from the local HF cache with HF_HUB_OFFLINE=1;
2. greedy generation is deterministic (two runs give identical tokens);
3. nnsight captures the residual stream after every decoder block, and it matches
   transformers' `output_hidden_states` (so our hooks read what we think they read);
4. a long prompt (default 16K tokens, the RQ2 context cap) fits with capture on one A100-40GB.

Writes `<out>/<model>.json` with timings, peak memory and pass/fail per check.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

SKELETON = '''import json
from pathlib import Path


class Settings:
    def __init__(self, path: Path):
        self.path = path
        self.values: dict[str, str] = {}

    def load(self) -> None:
        """Read key/value pairs from the JSON file at self.path into self.values."""
'''


def _gpu_mem_gb(torch) -> float:
    return torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0.0


def run(model_key: str, long_tokens: int, max_new_tokens: int) -> dict:
    import torch
    from nnsight import LanguageModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from rg5 import models
    from rg5.prompts import build_prompt

    spec = models.get(model_key)
    rev = models.pinned_revision(model_key)
    torch.manual_seed(0)
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    report: dict = {"model": model_key, "hf_id": spec.hf_id, "revision": rev, "dtype": str(dtype)}
    report["checks"] = checks = {}

    t0 = time.monotonic()
    tok = AutoTokenizer.from_pretrained(spec.hf_id, revision=rev)
    hf = AutoModelForCausalLM.from_pretrained(
        spec.hf_id, revision=rev, torch_dtype=dtype, device_map="cuda", attn_implementation="sdpa"
    ).eval()
    report["load_s"] = round(time.monotonic() - t0, 1)
    checks["n_layers"] = len(hf.model.layers) == spec.n_layers

    prompt = build_prompt(spec, tok, SKELETON)
    ids = tok(prompt, return_tensors="pt", add_special_tokens=not spec.instruct).to("cuda")

    # 2. deterministic greedy generation
    gen = []
    for _ in range(2):
        t0 = time.monotonic()
        with torch.no_grad():
            out = hf.generate(
                **ids, do_sample=False, max_new_tokens=max_new_tokens, pad_token_id=tok.eos_token_id
            )
        gen.append(out[0, ids["input_ids"].shape[1] :].tolist())
        report["generate_s"] = round(time.monotonic() - t0, 2)
    checks["greedy_deterministic"] = gen[0] == gen[1]
    report["completion"] = tok.decode(gen[0], skip_special_tokens=True)

    # 3. nnsight residual capture == output_hidden_states
    lm = LanguageModel(hf, tokenizer=tok)
    with torch.no_grad():
        ref = hf(**ids, output_hidden_states=True).hidden_states  # (emb, block_1..block_L)
        with lm.trace(ids["input_ids"]):
            saved = [layer.output.save() for layer in lm.model.layers]
    # Decoder blocks return a tuple in older transformers and a tensor in newer ones.
    tuple_out = isinstance(saved[0], tuple)
    resid = [s[0] if tuple_out else s for s in saved]
    # The last entry of hidden_states has the final norm applied, so compare blocks 1..L-1.
    max_err = max(
        (resid[i].float() - ref[i + 1].float()).abs().max().item() for i in range(spec.n_layers - 1)
    )
    report["capture_max_abs_err"] = max_err
    checks["nnsight_matches_hidden_states"] = max_err < 1e-3

    # 4. long prompt with capture at every layer, last-token residuals only kept
    torch.cuda.reset_peak_memory_stats()
    text = "".join(f"def helper_{i}(x):\n    return x + {i}\n\n" for i in range(long_tokens // 8))
    long_ids = tok(text, return_tensors="pt").input_ids[:, :long_tokens].to("cuda")
    t0 = time.monotonic()
    try:
        with torch.no_grad(), lm.trace(long_ids):
            outs = [layer.output[0] if tuple_out else layer.output for layer in lm.model.layers]
            last = [o[:, -1, :].save() for o in outs]
        torch.cuda.synchronize()
        report["long_prompt_tokens"] = int(long_ids.shape[1])
        report["long_prompt_s"] = round(time.monotonic() - t0, 2)
        report["long_prompt_peak_gb"] = round(_gpu_mem_gb(torch), 1)
        checks["long_prompt_fits"] = len(last) == spec.n_layers
    except torch.cuda.OutOfMemoryError as e:
        report["long_prompt_error"] = str(e)[:300]
        checks["long_prompt_fits"] = False

    report["ok"] = all(checks.values())
    return report


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m rg5.smoke")
    p.add_argument("--model", required=True)
    p.add_argument("--out", type=Path, default=Path("runs/smoke"))
    p.add_argument("--long-tokens", type=int, default=16_384)
    p.add_argument("--max-new-tokens", type=int, default=128)
    args = p.parse_args(argv)
    if os.environ.get("HF_HUB_OFFLINE") != "1":
        print("warning: HF_HUB_OFFLINE is not 1; compute nodes have no internet")
    report = run(args.model, args.long_tokens, args.max_new_tokens)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"{args.model}.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "completion"}, indent=2))
    raise SystemExit(0 if report["ok"] else 1)


if __name__ == "__main__":
    main()
