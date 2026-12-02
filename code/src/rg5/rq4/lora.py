"""RQ4c: post-training restricted to the layers where RQ1/RQ2 located the failure.

RQ1/RQ2 found that crashing tokens lack late-MLP support in all five models and that the
information that corrects a wrong name enters at 63-79% of depth (CodeLlama: the middle of
the network). If that is where the failure lives, LoRA on that band should repair at least
as much as LoRA on all layers with the same number of trainable parameters, and more than
LoRA on an equal band elsewhere.

Variants (same data, steps, seed; trainable parameters matched by rank):
- targeted: the last third of the layers (CodeLlama: the middle third), rank r_band;
- all: every layer, rank r_all, with r_band = round(r_all * n_layers / band);
- random: a contiguous band of the same size that does not overlap the targeted band,
  placed by a seeded draw;
- targeted_mlp / targeted_attn: the targeted band with only MLP or only attention
  projections (run only if `targeted` beats `all` and `random` on dev).

Data (`data`, CPU): targets from training-pool repositories only (study/repos.csv split ==
train; candidates from rg5.data.targets), at most `--per-repo` per repository, seeded. The
prompt is exactly the generation prompt (rg5.prompts.target_prompt, "none" condition); the
completion is what a correct answer looks like in that format: for instruct models the
ground truth in one ```python block, for StarCoder2 (FIM) the body after the target head
(classes are generated method by method with FIM, so StarCoder2 trains on functions and
methods only). Loss is on completion tokens only.

    python -m rg5.rq4.lora data --models qwen25-coder-7b ... --candidates data/study/candidates \
        --repos study/repos.csv --out $RG5_WORK/rq4/lora/data
    python -m rg5.rq4.lora train --model qwen25-coder-7b --variant targeted \
        --data $RG5_WORK/rq4/lora/data --out $RG5_WORK/rq4/lora
Then generate with rg5.generate, RG5_WEIGHTS=<out>/<model>/<variant>/merged and
--condition rq4_lora_<variant>.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

VARIANTS = ("targeted", "all", "random", "targeted_mlp", "targeted_attn")
ATTN = ("q_proj", "k_proj", "v_proj", "o_proj")
MLP = ("gate_proj", "up_proj", "down_proj")


def bands(n_layers: int, model: str, seed: int = 0) -> dict[str, list[int]]:
    """Layer lists of the variants for a model with n_layers layers."""
    k = round(n_layers / 3)
    target = list(range(k, 2 * k)) if model.startswith("codellama") else list(range(n_layers - k, n_layers))
    starts = [s for s in range(0, n_layers - k + 1) if not set(range(s, s + k)) & set(target)]
    s = random.Random(seed).choice(starts)
    return {"targeted": target, "all": list(range(n_layers)), "random": list(range(s, s + k)),
            "targeted_mlp": target, "targeted_attn": target}  # fmt: skip


def ranks(n_layers: int, r_all: int = 8) -> dict[str, int]:
    k = round(n_layers / 3)
    rb = round(r_all * n_layers / k)
    return {"all": r_all, "targeted": rb, "random": rb, "targeted_mlp": rb, "targeted_attn": rb}


def completion_for(spec, t: dict) -> str | None:
    from rg5.prompts import target_head

    if spec.fim:
        if t["kind"] == "class":
            return None
        head = target_head(t)
        gt = t["ground_truth"]
        if not gt.startswith(head):
            return None
        return gt[len(head) :]
    return "```python\n" + t["ground_truth"].rstrip() + "\n```"


def data(args) -> None:
    """Build the SFT examples for every model in one pass over the candidate files (they are
    large; parsing them once per model was the slow part). Each model gets the same targets,
    except those its format cannot take (StarCoder2: no classes) or too long for it."""
    from transformers import AutoTokenizer

    from rg5 import models
    from rg5.prompts import target_prompt

    specs = [models.get(m) for m in args.models]
    toks = {s.key: AutoTokenizer.from_pretrained(s.hf_id, revision=models.pinned_revision(s.key))
            for s in specs}  # fmt: skip
    with args.repos.open() as f:
        train = sorted(r["full_name"] for r in csv.DictReader(f) if r["split"] == "train")
    rng = random.Random(args.seed)
    rows = {s.key: [] for s in specs}
    stats = {s.key: {"repos": 0, "too_long": 0, "no_completion": 0, "bad": 0} for s in specs}
    for j, repo in enumerate(train):
        path = args.candidates / (repo.replace("/", "__") + ".jsonl")
        if not path.exists() or path.stat().st_size == 0:
            continue
        cands = [json.loads(ln) for ln in path.open() if ln.strip()]
        rng.shuffle(cands)
        cands = cands[: args.per_repo * 4]  # enough after length filters
        for spec in specs:
            tok, st, n = toks[spec.key], stats[spec.key], 0
            for t in cands:
                if n >= args.per_repo:
                    break
                try:
                    comp = completion_for(spec, t)
                    if comp is None:
                        st["no_completion"] += 1
                        continue
                    prompt = target_prompt(spec, tok, t, args.context_chars)
                except (StopIteration, SyntaxError, ValueError, KeyError):
                    st["bad"] += 1
                    continue
                n_p = len(tok(prompt, add_special_tokens=not spec.instruct).input_ids)
                n_c = len(tok(comp, add_special_tokens=False).input_ids)
                if n_p + n_c + 1 > args.max_len:
                    st["too_long"] += 1
                    continue
                rows[spec.key].append({"repo": repo, "target_id": t["target_id"],
                                       "granularity": t["granularity"], "prompt": prompt,
                                       "completion": comp, "n_prompt": n_p, "n_completion": n_c})  # fmt: skip
                n += 1
            st["repos"] += n > 0
        if j % 50 == 0:
            print(f"{j}/{len(train)} repos", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    for spec in specs:
        rs = rows[spec.key]
        random.Random(args.seed).shuffle(rs)
        rs = rs[: args.max_examples]
        with (args.out / f"{spec.key}.jsonl").open("w") as f:
            for r in rs:
                f.write(json.dumps(r) + "\n")
        st = stats[spec.key] | {"examples": len(rs),
                                "tokens": sum(r["n_prompt"] + r["n_completion"] for r in rs)}  # fmt: skip
        (args.out / f"{spec.key}_stats.json").write_text(json.dumps(st, indent=1))
        print(json.dumps({"model": spec.key, **st}))


def train(args) -> None:
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from rg5 import models

    spec, rev = models.get(args.model), models.pinned_revision(args.model)
    torch.manual_seed(args.seed)
    tok = AutoTokenizer.from_pretrained(spec.hf_id, revision=rev)
    model = AutoModelForCausalLM.from_pretrained(
        spec.hf_id, revision=rev, dtype=torch.bfloat16, device_map="cuda",
        attn_implementation="sdpa")  # fmt: skip
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    n = model.config.num_hidden_layers
    layers, r = bands(n, spec.key, args.seed)[args.variant], ranks(n, args.r_all)[args.variant]
    mods = {"targeted_mlp": MLP, "targeted_attn": ATTN}.get(args.variant, ATTN + MLP)
    if args.variant in ("targeted_mlp", "targeted_attn"):
        r = round(r * (len(ATTN) + len(MLP)) / len(mods))  # rough parameter match
    cfg = LoraConfig(r=r, lora_alpha=2 * r, lora_dropout=0.05, target_modules=list(mods),
                     layers_to_transform=layers, task_type="CAUSAL_LM")  # fmt: skip
    model = get_peft_model(model, cfg)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    rows = [json.loads(ln) for ln in (args.data / f"{spec.key}.jsonl").open()]
    if args.limit:
        rows = rows[: args.limit]
    eos = tok.eos_token or ""
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr,
                            weight_decay=0.0)  # fmt: skip
    steps = (len(rows) * args.epochs) // args.accum
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / max(1, steps // 20)) * max(0.0, 1 - s / max(1, steps)))
    out = args.out / spec.key / args.variant
    out.mkdir(parents=True, exist_ok=True)
    log = (out / "train_log.jsonl").open("a")
    model.train()
    step, run_loss = 0, 0.0
    order = [i for _ in range(args.epochs) for i in random.Random(args.seed).sample(range(len(rows)), len(rows))]
    for k, i in enumerate(order):
        r_ = rows[i]
        p_ids = tok(r_["prompt"], add_special_tokens=not spec.instruct).input_ids
        c_ids = tok(r_["completion"] + eos, add_special_tokens=False).input_ids
        ids = torch.tensor([p_ids + c_ids], device="cuda")
        labels = ids.clone()
        labels[0, : len(p_ids)] = -100
        loss = model(input_ids=ids, labels=labels).loss / args.accum
        loss.backward()
        run_loss += float(loss)
        if (k + 1) % args.accum == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            log.write(json.dumps({"step": step, "loss": round(run_loss, 4),
                                  "lr": sched.get_last_lr()[0]}) + "\n")  # fmt: skip
            log.flush()
            run_loss = 0.0
    model.save_pretrained(out / "adapter")
    meta = {"model": spec.key, "variant": args.variant, "layers": layers, "rank": r,
            "modules": list(mods), "trainable_params": n_train, "examples": len(rows),
            "epochs": args.epochs, "steps": step, "lr": args.lr, "accum": args.accum, "seed": args.seed}  # fmt: skip
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    if args.merge:
        merged = model.merge_and_unload()
        merged.save_pretrained(out / "merged", safe_serialization=True)
        tok.save_pretrained(out / "merged")
    print(json.dumps(meta))


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m rg5.rq4.lora")
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("data")
    a.add_argument("--models", nargs="+", required=True)
    a.add_argument("--candidates", type=Path, required=True)
    a.add_argument("--repos", type=Path, default=Path("study/repos.csv"))
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--per-repo", type=int, default=8)
    a.add_argument("--max-examples", type=int, default=6000)
    a.add_argument("--max-len", type=int, default=8192)
    a.add_argument("--context-chars", type=int, default=20_000)
    a.add_argument("--seed", type=int, default=0)
    t = sub.add_parser("train")
    t.add_argument("--model", required=True)
    t.add_argument("--variant", choices=VARIANTS, required=True)
    t.add_argument("--data", type=Path, required=True)
    t.add_argument("--out", type=Path, required=True)
    t.add_argument("--r-all", type=int, default=8)
    t.add_argument("--lr", type=float, default=1e-4)
    t.add_argument("--epochs", type=int, default=1)
    t.add_argument("--accum", type=int, default=16)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--limit", type=int)
    t.add_argument("--merge", action="store_true")
    args = p.parse_args(argv)
    {"data": data, "train": train}[args.cmd](args)


if __name__ == "__main__":
    main()
