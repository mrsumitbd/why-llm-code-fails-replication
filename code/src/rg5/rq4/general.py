"""RQ4c: does layer-targeted fine-tuning cost general coding ability?

HumanEval (164) and MBPP full test (500), greedy, pass@1, for a base model and for its
merged LoRA weights (RG5_WEIGHTS-style path). Instruct models get the RG5 system line and
the task in their chat template and answer in a ```python block; StarCoder2 (base)
continues the HumanEval prompt and, for MBPP, a docstring-and-tests prompt. Each program
runs in a fresh Python subprocess with a 10 s timeout. The paired comparison with the base
model (McNemar) is done in rg5.rq4.report.

    python -m rg5.rq4.general --model qwen25-coder-7b --data $RG5_WORK/rq4/general \
        --out $RG5_WORK/rq4/general/results [--weights .../merged --tag targeted]
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

SYSTEM = "You are an expert Python programmer. Reply with the complete code in one ```python block."


def tasks(data: Path) -> list[dict]:
    import pandas as pd

    out = []
    he = pd.read_parquet(data / "openai_humaneval" / "test-00000-of-00001.parquet")
    for r in he.itertuples():
        out.append({"bench": "humaneval", "id": r.task_id, "prompt": r.prompt,
                    "test": r.test + f"\ncheck({r.entry_point})\n", "entry": r.entry_point})  # fmt: skip
    mb = pd.read_parquet(data / "full" / "test-00000-of-00001.parquet")
    for r in mb.itertuples():
        tests = list(r.test_list)
        out.append({"bench": "mbpp", "id": f"mbpp/{r.task_id}", "text": r.text,
                    "setup": r.test_setup_code or "", "tests": tests,
                    "test": (r.test_setup_code or "") + "\n" + "\n".join(tests) + "\n"})  # fmt: skip
    return out


def prompt_of(spec, tok, t: dict) -> str:
    if t["bench"] == "humaneval":
        if not spec.instruct:
            return t["prompt"].strip()  # as bigcode-evaluation-harness does
        user = f"Complete this function:\n```python\n{t['prompt'].rstrip()}\n```"
    else:
        if not spec.instruct:
            return f'"""\n{t["text"]}\n{t["tests"][0]}\n"""\n'
        user = f"{t['text']}\nYour code should pass this test:\n{t['tests'][0]}"
    msgs = [{"role": "user", "content": SYSTEM + "\n\n" + user}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def program_of(spec, t: dict, completion: str) -> str:
    m = re.search(r"```(?:python)?\n(.*?)(?:```|$)", completion, re.S)
    code = m.group(1) if m else completion
    if t["bench"] == "humaneval" and (not spec.instruct or f"def {t['entry']}" not in code):
        code = (t["prompt"].strip() if not spec.instruct else t["prompt"]) + code
    return code + "\n\n" + t["test"]


def run_program(code: str, timeout: float = 10.0) -> bool:
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "prog.py"
        f.write_text(code)
        try:
            r = subprocess.run([sys.executable, str(f)], cwd=d, capture_output=True,
                               timeout=timeout)  # fmt: skip
        except subprocess.TimeoutExpired:
            return False
        return r.returncode == 0


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m rg5.rq4.general")
    p.add_argument("--model", required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--weights", help="merged fine-tuned weights (default: the pinned base)")
    p.add_argument("--tag", default="base")
    args = p.parse_args(argv)

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    from rg5 import models

    spec, rev = models.get(args.model), models.pinned_revision(args.model)
    tok = AutoTokenizer.from_pretrained(spec.hf_id, revision=rev)
    ts = tasks(args.data)
    prompts = [prompt_of(spec, tok, t) for t in ts]
    src = {"model": args.weights, "tokenizer": spec.hf_id, "tokenizer_revision": rev} \
        if args.weights else {"model": spec.hf_id, "revision": rev}  # fmt: skip
    llm = LLM(**src, dtype="bfloat16", seed=0, max_model_len=4096, gpu_memory_utilization=0.85)
    # base model: stop sequences of bigcode-evaluation-harness (HumanEval and MBPP tasks)
    stops = {"humaneval": ["\nclass", "\ndef", "\n#", "\n@", "\nprint", "\nif", "\n```"],
             "mbpp": ["\nclass", "\nassert", '\n"""', "\nprint", "\nif", "\n<|/", "\n```"]}
    # StarCoder2 emits <file_sep> and starts another file instead of EOS (as in rg5.generate)
    stop_ids = None if spec.instruct else sorted(tok.all_special_ids)
    sps = [SamplingParams(temperature=0.0, max_tokens=768, seed=0,
                          stop=None if spec.instruct else stops[t["bench"]],
                          stop_token_ids=stop_ids) for t in ts]  # fmt: skip
    outs = llm.generate(prompts, sps)
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for t, o in zip(ts, outs, strict=True):
        c = o.outputs[0].text
        ok = run_program(program_of(spec, t, c))
        rows.append({"model": spec.key, "tag": args.tag, "bench": t["bench"], "id": t["id"],
                     "passed": ok, "completion": c})  # fmt: skip
    with (args.out / f"{spec.key}_{args.tag}.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    for b in ("humaneval", "mbpp"):
        rs = [r for r in rows if r["bench"] == b]
        print(json.dumps({"model": spec.key, "tag": args.tag, "bench": b, "n": len(rs),
                          "pass@1": round(sum(r["passed"] for r in rs) / len(rs), 4)}))  # fmt: skip


if __name__ == "__main__":
    main()
