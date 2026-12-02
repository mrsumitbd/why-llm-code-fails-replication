"""Greedy generation for extracted targets, with a ledger so nothing is generated twice.

    python -m rg5.generate --model qwen25-coder-7b --targets targets.jsonl --out runs/gen

Each generation is keyed by gen_key = sha1(target_id, model, revision, condition, prompt
sha256, decoding settings). Before generating, every existing shard under
<out>/<model>/ is scanned and keys already present are skipped, so reruns, extra targets
and new conditions only generate what is missing. Each record keeps the exact prompt,
the completion, its token ids and per-token logprobs (the chosen token and top-k), so the
same generation can later be replayed through nnsight for activations.

Backend: vLLM when importable (fast), else transformers `generate` (slow, same outputs up to
kernel-level numerics).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

from rg5 import fim_class, models
from rg5.prompts import target_prompt

CONDITION = "none"  # in-file context only; RQ3 conditions via --condition/--contexts
TOP_LOGPROBS = 5
MIN_ROOM = 256  # fewest new tokens worth generating


# Token budget from the data (2026-11-11): about 4x the 99th percentile of the original
# implementations' length (pilot: functions 662 tokens, classes 1,673), rounded up to a
# multiple of 512. The pilot's 1,024/2,048 cut off 60 of 2,490 targets mid-code.
MAX_NEW_TOKENS = {"function": 3072, "class": 7168}


def decoding(granularity: str) -> dict:
    return {
        "temperature": 0.0,
        "max_new_tokens": MAX_NEW_TOKENS["class" if granularity == "class" else "function"],
        "seed": 0,
    }


def gen_key(
    target_id: str, model: str, revision: str, condition: str, prompt: str, dec: dict
) -> str:
    h = hashlib.sha256(prompt.encode()).hexdigest()
    blob = json.dumps([target_id, model, revision, condition, h, dec], sort_keys=True)
    return hashlib.sha1(blob.encode()).hexdigest()


def load_ledger(out_dir: Path) -> set[str]:
    keys = set()
    for shard in out_dir.glob("*.jsonl"):
        with shard.open() as f:
            for line in f:
                try:
                    keys.add(json.loads(line)["gen_key"])
                except (json.JSONDecodeError, KeyError):
                    continue  # partial last line from a killed job
    return keys


_ENGINES: dict = {}


def _vllm_generate(spec, rev, prompts, decs, max_len, stop_ids=None):
    from vllm import LLM, SamplingParams

    # RQ4c: RG5_WEIGHTS points at merged fine-tuned weights (tokenizer stays the pinned one)
    weights = os.environ.get("RG5_WEIGHTS")
    key = (weights or spec.hf_id, rev, max_len)
    if key not in _ENGINES:
        src = {"model": weights, "tokenizer": spec.hf_id, "tokenizer_revision": rev} if weights \
            else {"model": spec.hf_id, "revision": rev}
        _ENGINES[key] = LLM(
        **src, dtype="bfloat16", seed=0, max_model_len=max_len,
        gpu_memory_utilization=float(os.environ.get("RG5_GPU_MEM_UTIL", "0.90")), enable_prefix_caching=True,
    )  # fmt: skip
    llm = _ENGINES[key]
    params = [
        SamplingParams(
            temperature=0.0,
            max_tokens=d["max_new_tokens"],
            seed=0,
            logprobs=TOP_LOGPROBS,
            stop_token_ids=stop_ids,
            stop=d.get("stop"),
        )
        for d in decs
    ]
    # Generate in chunks so each finished chunk is written (and ledgered) before the next
    # starts: a job killed at its walltime keeps everything done so far.
    chunk = int(os.environ.get("RG5_CHUNK", "50"))
    for i in range(0, len(prompts), chunk):
        yield from _vllm_records(llm.generate(prompts[i : i + chunk], params[i : i + chunk]))


def _vllm_records(outs):
    for o in outs:
        c = o.outputs[0]
        chosen, top = [], []
        for tid, lp in zip(c.token_ids, c.logprobs or []):
            chosen.append(lp[tid].logprob)
            top.append({str(k): round(v.logprob, 4) for k, v in lp.items()})
        yield {
            "prompt_tokens": len(o.prompt_token_ids),
            "completion": c.text,
            "token_ids": list(c.token_ids),
            "token_logprobs": [round(x, 5) for x in chosen],
            "top_logprobs": top,
            "finish_reason": c.finish_reason,
        }


def _hf_generate(spec, rev, prompts, decs, max_len, stop_ids=None):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    key = ("hf", spec.hf_id, rev)
    if key not in _ENGINES:
        _ENGINES[key] = (
            AutoTokenizer.from_pretrained(spec.hf_id, revision=rev),
            AutoModelForCausalLM.from_pretrained(
                spec.hf_id, revision=rev, torch_dtype=torch.bfloat16, device_map="cuda"
            ).eval(),
        )
    tok, m = _ENGINES[key]
    for p, d in zip(prompts, decs):
        ids = tok(p, return_tensors="pt", add_special_tokens=not spec.instruct).input_ids.cuda()
        ids = ids[:, -(max_len - d["max_new_tokens"]) :]
        with torch.no_grad():
            g = m.generate(
                ids, do_sample=False, max_new_tokens=d["max_new_tokens"], output_scores=True,
                return_dict_in_generate=True, pad_token_id=tok.eos_token_id,
                eos_token_id=stop_ids or tok.eos_token_id,
            )  # fmt: skip
        new = g.sequences[0, ids.shape[1] :].tolist()
        chosen, top = [], []
        for tid, s in zip(new, g.scores):
            lp = torch.log_softmax(s[0].float(), -1)
            v, i = lp.topk(TOP_LOGPROBS)
            chosen.append(round(lp[tid].item(), 5))
            top.append({str(k): round(x, 4) for k, x in zip(i.tolist(), v.tolist())})
        eos = new and new[-1] in (stop_ids or [tok.eos_token_id])
        yield {
            "prompt_tokens": ids.shape[1],
            "completion": tok.decode(new, skip_special_tokens=True),
            "token_ids": new,
            "token_logprobs": chosen,
            "top_logprobs": top,
            "finish_reason": "stop" if eos else "length",
        }


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m rg5.generate")
    p.add_argument("--model", required=True)
    p.add_argument("--targets", type=Path, nargs="+", required=True, help="targets.jsonl file(s)")
    p.add_argument("--out", type=Path, default=Path("runs/generations"))
    p.add_argument(
        "--max-model-len", type=int, default=int(os.environ.get("RG5_MAX_MODEL_LEN", "12288"))
    )
    p.add_argument("--context-chars", type=int, default=20_000)
    p.add_argument("--backend", choices=["auto", "vllm", "hf", "steer"], default="auto")
    p.add_argument("--steer", help="RQ4a steering config (JSON; rg5.rq4.steer), --backend steer")
    p.add_argument("--limit", type=int)
    p.add_argument("--only", type=Path, help="CSV of model,target_id rows to (re)generate")
    p.add_argument("--condition", default=CONDITION, help="RQ3 context condition (rg5.rq3.prompts)")
    p.add_argument("--contexts", type=Path, nargs="*", default=[], help="rg5.rq3.context output")
    args = p.parse_args(argv)
    cond = args.condition
    segs: dict = {}
    for path in args.contexts:
        for ln in path.open():
            r = json.loads(ln)
            if "segments" in r:
                segs[r["target_id"]] = r["segments"]
    steer_cfg = json.loads(args.steer) if args.steer else None
    if (args.backend == "steer") != (steer_cfg is not None):
        raise SystemExit("--backend steer and --steer go together")
    if steer_cfg is not None and (cond == CONDITION or segs):
        raise SystemExit("--backend steer needs its own --condition (rq4_*) and no --contexts")
    args.steer_cfg = steer_cfg
    weights = os.environ.get("RG5_WEIGHTS")
    if weights and (cond == CONDITION or segs or steer_cfg is not None):
        raise SystemExit("RG5_WEIGHTS needs its own --condition (rq4_lora_*), no contexts or steering")
    if cond != CONDITION and not segs and steer_cfg is None and not weights:
        raise SystemExit(f"--condition {cond} needs --contexts")

    def with_ctx(t: dict, prompt: str, room: int = 1024) -> str:
        """The condition's prompt; segments are shortened (x0.8 steps, recorded in
        context_scale) when the prompt would leave fewer than `room` tokens to generate."""
        if cond == CONDITION or not segs:
            return prompt
        from rg5.rq3.prompts import with_context

        scale = 1.0
        while True:
            out = with_context(prompt, segs[t["target_id"]], cond, scale)[0]
            n = len(tok(out, add_special_tokens=not spec.instruct).input_ids)
            if n + room <= args.max_model_len or scale < 0.2:
                scales[t["target_id"]] = round(scale, 3)
                return out
            scale *= 0.8

    scales: dict = {}

    args.with_ctx = with_ctx
    args.scales = scales
    only = None
    if args.only:
        rows = [ln.split(",") for ln in args.only.read_text().splitlines()[1:] if ln.strip()]
        only = {tid.strip() for m, tid in rows if m.strip() == args.model}

    from transformers import AutoTokenizer

    spec = models.get(args.model)
    rev = models.pinned_revision(args.model)
    tok = AutoTokenizer.from_pretrained(spec.hf_id, revision=rev)
    out_dir = args.out / args.model
    out_dir.mkdir(parents=True, exist_ok=True)
    done = load_ledger(out_dir)

    todo, skipped, class_todo = [], [], []
    lines = [ln for path in args.targets for ln in path.open() if ln.strip()]
    for line in lines:
        t = json.loads(line)
        if only is not None and t["target_id"] not in only:
            continue
        if spec.fim and t["kind"] == "class":
            # one FIM task per method, filled in order (rg5.fim_class); keyed by the
            # first method's prompt
            first = fim_class.methods(t)[0]
            if segs and t["target_id"] not in segs:
                continue
            prompt = with_ctx(t, fim_class.method_prompt(t, {}, first, args.context_chars))
            dec = {**decoding("function"), "fim_per_method": True}
            key = gen_key(t["target_id"], spec.key, rev, cond, prompt, dec)
            if key not in done:
                class_todo.append((t, prompt, dec, key))
            continue
        if segs and t["target_id"] not in segs:
            continue
        prompt = with_ctx(t, target_prompt(spec, tok, t, args.context_chars))
        dec = decoding(t["granularity"])
        key = gen_key(t["target_id"], spec.key, rev, cond, prompt, dec)
        if key in done:
            continue
        # A smaller --max-model-len (e.g. on a 20 GB MIG slice) cannot hold every prompt.
        # Skip prompts that leave < MIN_ROOM tokens to generate (vLLM would abort the whole
        # batch) and cap the rest; both are recorded so the analysis can use the subset of
        # targets every model completed under the same budget.
        n_prompt = len(tok(prompt, add_special_tokens=not spec.instruct).input_ids)
        room = args.max_model_len - n_prompt
        if room < MIN_ROOM:
            skipped.append({"target_id": t["target_id"], "prompt_tokens": n_prompt,
                            "max_model_len": args.max_model_len})  # fmt: skip
            continue
        cap = min(dec["max_new_tokens"], room)
        todo.append((t, prompt, dec, key, cap))
    if skipped:
        with (out_dir / "skipped_too_long.jsonl").open("a") as f:
            for r in skipped:
                f.write(json.dumps(r) + "\n")
        print(f"{spec.key}: skipped {len(skipped)} prompts longer than the budget", flush=True)
    if args.limit:
        todo, class_todo = todo[: args.limit], class_todo[: args.limit]
    print(f"{spec.key}: {len(done)} already in ledger, {len(todo)} to generate"
          + (f", {len(class_todo)} classes method by method" if class_todo else ""), flush=True)  # fmt: skip
    if not todo and not class_todo:
        return

    use_vllm = args.backend == "vllm"
    if args.backend == "auto":
        try:
            import vllm  # noqa: F401

            use_vllm = True
        except ImportError:
            use_vllm = False
    gen = _vllm_generate if use_vllm else _hf_generate
    if steer_cfg is not None:
        from rg5.rq4.steer import make_generate

        gen, use_vllm = make_generate(steer_cfg), False
    # A FIM middle ends at <|endoftext|>, but StarCoder2 often emits <file_sep> and starts
    # inventing the next file; stop at any special token (greedy, so the kept tokens are the
    # same as without the stop).
    stop_ids = sorted(tok.all_special_ids) if spec.fim else None
    shard = (
        out_dir
        / f"{time.strftime('%Y%m%dT%H%M%S')}-{os.environ.get('SLURM_JOB_ID', 'local')}.jsonl"
    )
    t0 = time.monotonic()
    backend = "steer" if steer_cfg is not None else ("vllm" if use_vllm else "hf")
    base = {"model": spec.key, "hf_id": spec.hf_id, "revision": rev, "condition": cond,
            "backend": backend}  # fmt: skip
    if weights:
        base["weights"] = weights
    if steer_cfg is not None:
        base["steer"] = {k: v for k, v in steer_cfg.items() if k != "items"}
    if class_todo:
        _generate_classes(
            class_todo, spec, rev, tok, gen, stop_ids, args, shard, {**base, "prompt_format": "fim"}
        )
    prompts = [x[1] for x in todo]
    decs = [{**x[2], "max_new_tokens": x[4]} for x in todo]
    if steer_cfg is not None:
        from rg5.rq4.steer import item_of

        steer_cfg["items"] = [item_of(x[0]) for x in todo]
    with shard.open("a") as f:
        for (t, prompt, dec, key, cap), res in zip(
            todo, gen(spec, rev, prompts, decs, args.max_model_len, stop_ids)
        ):
            rec = {
                "gen_key": key, "target_id": t["target_id"], "repo": t["repo"],
                "model": spec.key, "hf_id": spec.hf_id, "revision": rev, "condition": cond,
                "decoding": dec, "max_new_tokens_effective": cap,
                "context_scale": scales.get(t["target_id"], 1.0),
                "prompt_format": "fim" if spec.fim else ("chat" if spec.instruct else "completion"), "backend": backend,
                **({"steer": base["steer"]} if "steer" in base else {}),
                "prompt": prompt, **res,
            }  # fmt: skip
            f.write(json.dumps(rec) + "\n")
            f.flush()
    n = len(todo) + len(class_todo)
    print(f"wrote {n} generations to {shard} in {time.monotonic() - t0:.0f}s")


def _generate_classes(class_todo, spec, rev, tok, gen, stop_ids, args, shard, base) -> None:
    """Round r fills method r of every class still having one; bodies feed later prompts."""
    state = []
    for t, prompt, dec, key in class_todo:
        items = fim_class.class_items(t)
        state.append({"t": t, "prompt": prompt, "dec": dec, "key": key, "items": items,
                      "todo": fim_class.methods(t), "bodies": {}, "parts": []})  # fmt: skip
    rnd = 0
    while active := [s for s in state if s["todo"]]:
        batch = []
        for s in active:
            i = s["todo"].pop(0)
            p = args.with_ctx(s["t"], fim_class.method_prompt(s["t"], s["bodies"], i, args.context_chars))
            room = args.max_model_len - len(tok(p, add_special_tokens=True).input_ids)
            if room < MIN_ROOM:  # class too long for the budget: leave the body empty
                s["parts"].append({"item": i, "prompt": p, "skipped_too_long": True})
                s["bodies"][i] = ""
                continue
            batch.append((s, i, p, min(s["dec"]["max_new_tokens"], room)))
        if batch:
            # stop when the model moves on to the next member of the class (cut_body would
            # drop it anyway; greedy, so the kept text is the same and runs are faster)
            decs = [{**b[0]["dec"], "max_new_tokens": b[3],
                     "stop": [f"\n{b[0]['items'][b[1]].indent}{w}" for w in ("def ", "async def ", "@", "class ")]}
                    for b in batch]  # fmt: skip
            if getattr(args, "steer_cfg", None) is not None:
                from rg5.rq4.steer import item_of

                args.steer_cfg["items"] = [item_of(b[0]["t"]) for b in batch]
            for (s, i, p, cap), res in zip(
                batch, gen(spec, rev, [b[2] for b in batch], decs, args.max_model_len, stop_ids)
            ):
                s["bodies"][i] = fim_class.cut_body(res["completion"], s["items"][i].indent)
                s["parts"].append({"item": i, "prompt": p, "max_new_tokens_effective": cap, **res})
        rnd += 1
        print(f"{spec.key}: class round {rnd} done ({len(batch)} methods)", flush=True)
    with shard.open("a") as f:
        for s in state:
            parts = s["parts"]
            rec = {
                "gen_key": s["key"], "target_id": s["t"]["target_id"], "repo": s["t"]["repo"],
                **base, "decoding": s["dec"], "fim_per_method": True, "prompt": s["prompt"],
                "context_scale": args.scales.get(s["t"]["target_id"], 1.0),
                "completion": fim_class.assemble(s["t"], s["bodies"]),
                "finish_reason": "stop" if all(q.get("finish_reason") == "stop" for q in parts) else "length",
                "parts": parts,
            }  # fmt: skip
            f.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    main()
