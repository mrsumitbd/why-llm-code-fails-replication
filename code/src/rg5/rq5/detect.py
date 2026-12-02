"""RQ5 case C: does a model's internal state tell LLM-generated code from human-written code?

The reader is one of the four instruct models; the code it reads is, for every frozen
target, the original human-written code and the code each of the five models generated
for that target in RQ1 (the evaluated `generated` code). Every version is put after the
reader's own file-context prompt for the target, in a ```python fence, so only the code
differs. The reader's own code is its greedy output, so likelihood separates it trivially;
the informative comparisons are the other four generators (the usual setting: the
detector is not the generator). StarCoder2 is a generator but not a reader (its FIM prompt
takes a body, not a whole fenced unit).

Per sequence we keep the residual stream at every layer averaged over the code tokens
([L, d], fp16) and the mean log-probability of the code tokens, the standard zero-shot
detection signal (likelihood; Gehrmann et al., ACL 2019 demo; the baseline of DetectGPT,
Mitchell et al., ICML 2023). The prompt is run once per target and its KV cache is reused
(cropped back) for every version.

`probe` (CPU), per reader and generator: human vs that generator's code on the same
targets; repository-grouped folds (both versions of a target stay in one fold), nested
layer choice, probe vs mean log-probability by a repository bootstrap of the AUROC
difference.

    python -m rg5.rq5.detect capture --model qwen25-coder-7b --evals EVALS.jsonl \
        --gens $RG5_WORK/study/generations --targets study/targets_test.jsonl --out $RG5_WORK/rq5/detect_test
    python -m rg5.rq5.detect probe --dir $RG5_WORK/rq5/detect_test --out runs/rq5/caseC_test.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

GENERATORS = ("qwen25-coder-7b", "deepseek-coder-6.7b", "codellama-7b", "starcoder2-7b", "llama31-8b")


def _crop(cache, keep: int) -> None:
    """Cut the KV cache back to the prompt; transformers changed crop's argument from the
    length to keep (4.x) to minus the number of tokens to remove (5.x)."""
    import inspect

    if "tokens_to_remove" in inspect.signature(cache.crop).parameters:
        cache.crop(keep - cache.get_seq_length())
    else:
        cache.crop(keep)


def capture(a) -> None:
    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

    from rg5 import models
    from rg5.rq1.locate import load_gens
    from rg5.rq1.replay import prompt_ids

    spec, rev = models.get(a.model), models.pinned_revision(a.model)
    if not spec.instruct:
        raise SystemExit("readers are the instruct models")
    targets = {}
    for p in a.targets:
        for ln in open(p):
            t = json.loads(ln)
            targets[t["target_id"]] = t
    code: dict = {tid: {} for tid in targets}
    own: dict = {}
    for p in a.evals:
        for ln in open(p):
            r = json.loads(ln)
            if r["target_id"] in targets and r.get("generated") and r.get("condition", "none") in ("none", None):
                code[r["target_id"]][r["model"]] = r["generated"]
                if r["model"] == spec.key:
                    own[r["target_id"]] = r["gen_key"]
    gens = {k: v for k, v in load_gens(a.gens).items() if v.get("model") == spec.key}
    tok = AutoTokenizer.from_pretrained(spec.hf_id, revision=rev)
    model = AutoModelForCausalLM.from_pretrained(spec.hf_id, revision=rev, torch_dtype=torch.bfloat16,
                                                 device_map="cuda", attn_implementation="sdpa").eval()  # fmt: skip
    model.requires_grad_(False)
    layers = model.model.layers
    sl, pooled = {}, {}

    def hook(i):
        def f(_m, _inp, out):
            if "s" in sl:
                x = out[0] if isinstance(out, tuple) else out
                pooled[i] = x[0, sl["s"]].float().mean(0).cpu()

        return f

    hs = [layer.register_forward_hook(hook(i)) for i, layer in enumerate(layers)]
    a.out.mkdir(parents=True, exist_ok=True)
    meta, vecs = [], []
    for tid, versions in code.items():
        g = gens.get(own.get(tid))
        if g is None:
            continue
        t = targets[tid]
        pids = prompt_ids(tok, g["prompt"], g.get("prompt_tokens"))
        if len(pids) + 64 > a.max_len:
            continue
        sl.pop("s", None)
        with torch.no_grad():
            cache = DynamicCache()
            out = model.model(input_ids=torch.tensor([pids], device="cuda"), past_key_values=cache, use_cache=True)
            last_h = out.last_hidden_state[0, -1:]
        P = len(pids)
        for author, src in [("human", t["ground_truth"])] + [(m, versions[m]) for m in GENERATORS if m in versions]:
            body = src.rstrip()
            text = "```python\n" + body + "\n```"
            start, end = len("```python\n"), len("```python\n") + len(body)
            enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
            ids, offs = enc.input_ids, enc.offset_mapping
            idx = [k for k, (s0, e0) in enumerate(offs) if s0 >= start and e0 <= end and e0 > s0]
            if len(idx) < 2 or P + len(ids) > a.max_len:
                continue
            sl["s"] = slice(idx[0], idx[-1] + 1)  # positions within the continuation
            with torch.no_grad():
                h = model.model(input_ids=torch.tensor([ids], device="cuda"), past_key_values=cache,
                                use_cache=True).last_hidden_state[0]  # fmt: skip
                _crop(cache, P)
                # the logits for continuation token k come from position k-1 (k=0: the prompt's last)
                hh = torch.cat([last_h, h[:-1]], 0)
                lp = []
                for c0 in range(0, len(idx), 256):
                    sel = torch.tensor(idx[c0:c0 + 256], device="cuda")
                    lg = model.lm_head(hh[sel]).float().log_softmax(-1)
                    tgt = torch.tensor([ids[k] for k in idx[c0:c0 + 256]], device="cuda")
                    lp.append(lg.gather(1, tgt[:, None])[:, 0].cpu())
                    del lg
            lp = torch.cat(lp)
            meta.append({"target_id": tid, "repo": t["repo"], "granularity": t["granularity"],
                         "reader": spec.key, "author": author, "n_code_tokens": len(idx),
                         "mean_logprob": round(float(lp.mean()), 5)})  # fmt: skip
            vecs.append(torch.stack([pooled[i] for i in range(len(layers))]).to(torch.float16).numpy())
        del cache
        if len(meta) % 120 < 6:
            print(f"{len(meta)} sequences", flush=True)
    for h_ in hs:
        h_.remove()
    with (a.out / f"{spec.key}.jsonl").open("w") as f:
        for m in meta:
            f.write(json.dumps(m) + "\n")
    np.save(a.out / f"{spec.key}_pooled.npy", np.stack(vecs))
    print(json.dumps({"model": spec.key, "sequences": len(meta)}))


def probe(a) -> None:
    import numpy as np

    from rg5.rq1.early import auroc, cluster_bootstrap_diff, cv_auroc, fit_predict, group_folds

    res = {}
    for jl in sorted(a.dir.glob("*.jsonl")):
        allm = [json.loads(ln) for ln in jl.open()]
        Xall = np.load(jl.with_name(jl.stem + "_pooled.npy"), mmap_mode="r")
        res[jl.stem] = {}
        for gen in GENERATORS:
            # human vs this generator, on targets that have both versions
            both = {m["target_id"] for m in allm if m["author"] == gen} & {m["target_id"] for m in allm if m["author"] == "human"}
            keep = [i for i, m in enumerate(allm) if m["target_id"] in both and m["author"] in (gen, "human")]
            if len(both) < 50:
                continue
            meta, X = [allm[i] for i in keep], Xall[keep]
            y = np.array([m["author"] == gen for m in meta], dtype=float)
            groups = [m["repo"] for m in meta]
            folds = group_folds(groups)
            lp = np.array([m["mean_logprob"] for m in meta])
            layers = list(range(0, X.shape[1], a.layer_step))
            s, chosen = np.zeros(len(y)), []
            for tr, te in folds:
                inner = group_folds([groups[i] for i in tr], seed=1)
                best = max(layers, key=lambda la: cv_auroc(np.asarray(X[tr, la], np.float32), y[tr], inner))
                chosen.append(int(best))
                Xb = np.asarray(X[:, best], np.float32)
                s[te] = fit_predict(Xb[tr], y[tr], Xb[te])
            la = max(set(chosen), key=chosen.count)
            r = {"self": gen == jl.stem, "n_targets": len(both), "n_repos": len(set(groups)),
                 "logprob_auroc": round(auroc(y, lp), 4),  # higher likelihood = generated
                 "probe_auroc_nested": round(auroc(y, s), 4), "layers_chosen": chosen,
                 "shuffled_auroc_at_modal_layer": round(cv_auroc(np.asarray(X[:, la], np.float32), y, folds, shuffle_seed=0), 4),
                 "probe_vs_logprob": cluster_bootstrap_diff(y, s, lp, groups)}  # fmt: skip
            res[jl.stem][gen] = r
            print(jl.stem, gen, json.dumps(r), flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1))


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m rg5.rq5.detect")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("capture")
    s.add_argument("--model", required=True)
    s.add_argument("--evals", type=Path, nargs="+", required=True)
    s.add_argument("--gens", type=Path, required=True)
    s.add_argument("--targets", type=Path, nargs="+", required=True)
    s.add_argument("--max-len", type=int, default=16384)
    s.add_argument("--out", type=Path, required=True)
    s = sub.add_parser("probe")
    s.add_argument("--dir", type=Path, required=True)
    s.add_argument("--layer-step", type=int, default=2)
    s.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    {"capture": capture, "probe": probe}[a.cmd](a)


if __name__ == "__main__":
    main()
