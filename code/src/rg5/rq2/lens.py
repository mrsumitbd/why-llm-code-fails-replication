"""RQ2a: when is the emitted token settled? A tuned lens (Belrose et al. 2023) per model.

The logit lens (RQ1 replay) reads each layer's residual through the final norm and the
unembedding. Early layers are not in the output basis, so the logit lens makes decisions
look later than they are. A tuned lens learns one affine translator per layer,
h -> h + A_l h + b_l (A, b initialised to 0, so it starts as the logit lens), trained to
minimise KL(model output || lens output) on held-out code. Plan (Sumit, 2026-11-15):
train on source files of TRAIN-pool repositories (never test/dev), then read the RQ1
error and control tokens with it.

1. train (GPU): non-test .py files of seeded train-pool repos (checkout tars), packed into
   windows of --seq tokens; separate repos for validation. Reports per-layer validation KL
   of the logit lens and the tuned lens. Writes <model>_lens.pt and <model>_lens.json.
2. apply (GPU): the RQ1 replay's stored residuals ([tokens, L, d] at each analysed
   position) through the tuned lens: per layer log-prob and rank of the emitted token, and
   `tuned_first_top1_layer` (the first layer from which it is and stays top-1).
3. report (CPU): error vs matched control within each case, relative depth
   first_top1_layer / L (L if never), tuned lens next to logit lens, repository-bootstrap
   CIs; per model and per error class.

    python -m rg5.rq2.lens train --model qwen25-coder-7b --repos study/repos.csv \
        --src $RG5_WORK/study/src --out $RG5_WORK/rq2/lens
    python -m rg5.rq2.lens apply --model qwen25-coder-7b --lens $RG5_WORK/rq2/lens \
        --replay $RG5_WORK/rq1/test/replay --out $RG5_WORK/rq2/lens/test
    python -m rg5.rq2.lens report --rows $RG5_WORK/rq2/lens/test \
        --cases $RG5_WORK/rq1/test/cases.jsonl --out $RG5_WORK/rq2/lens/test_summary.json
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path


def train_repos(repos_csv: Path, split: str = "train") -> list[str]:
    """owner__name of every repository in the given split (study/repos.csv)."""
    with repos_csv.open() as f:
        return sorted(r["full_name"].replace("/", "__") for r in csv.DictReader(f)
                      if r["split"] == split)  # fmt: skip


def first_stable_top1(ranks) -> int | None:
    """First layer from which the token is and stays rank 0 (None if not even at the end)."""
    out = None
    for i in range(len(ranks) - 1, -1, -1):
        if ranks[i] != 0:
            break
        out = i
    return out


def depth(first: int | None, n_layers: int) -> float:
    return (n_layers if first is None else first) / n_layers


def windows(tok, texts: list[str], seq: int, limit: int) -> list[list[int]]:
    """Pack tokenised texts (separated by a newline) into windows of exactly `seq` tokens."""
    out, buf = [], []
    for t in texts:
        buf += tok(t + "\n\n", add_special_tokens=False).input_ids
        while len(buf) >= seq and len(out) < limit:
            out.append(buf[:seq])
            buf = buf[seq:]
        if len(out) >= limit:
            break
    return out


def corpus(src: Path, repos: list[str], files_per_repo: int, seed: int) -> list[str]:
    from rg5.rq2.patching import read_tar_sources

    rng = random.Random(seed)
    texts = []
    for r in repos:
        tar = src / f"{r}.tar"
        if not tar.exists():
            continue
        files = [(p, ln) for p, ln in read_tar_sources(tar) if 20 <= len(ln) <= 2000]
        rng.shuffle(files)
        texts += [f"# {p}\n" + "\n".join(ln) for p, ln in files[:files_per_repo]]
    rng.shuffle(texts)
    return texts


def _load(model_key: str):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from rg5 import models

    spec, rev = models.get(model_key), models.pinned_revision(model_key)
    tok = AutoTokenizer.from_pretrained(spec.hf_id, revision=rev)
    model = AutoModelForCausalLM.from_pretrained(
        spec.hf_id, revision=rev, dtype=torch.bfloat16, device_map="cuda",
        attn_implementation="sdpa",
    ).eval()  # fmt: skip
    model.requires_grad_(False)
    return spec, tok, model


def train(args) -> None:
    import math

    import torch

    spec, tok, model = _load(args.model)
    repos = train_repos(args.repos)
    if args.exclude:  # e.g. study/noassertion_review.csv: repositories dropped for licence
        with args.exclude.open() as f:
            drop = {r["repo"].replace("/", "__") for r in csv.DictReader(f)
                    if r.get("decision", "drop") == "drop"}  # fmt: skip
        repos = [r for r in repos if r not in drop]
    random.Random(args.seed).shuffle(repos)
    val_repos, tr_repos = repos[: args.val_repos], repos[args.val_repos :][: args.train_repos]
    tr = windows(tok, corpus(args.src, tr_repos, args.files_per_repo, args.seed), args.seq,
                 args.steps * args.batch)  # fmt: skip
    va = windows(tok, corpus(args.src, val_repos, args.files_per_repo, args.seed + 1), args.seq,
                 args.val_windows)  # fmt: skip
    print(f"train windows {len(tr)} from {len(tr_repos)} repos, val {len(va)}", flush=True)
    blocks, norm, head = model.model.layers, model.model.norm, model.lm_head
    L, d = len(blocks), model.config.hidden_size
    hs: dict = {}
    hooks = [b.register_forward_hook(lambda _m, _i, o, i=i: hs.__setitem__(
        i, o[0] if isinstance(o, tuple) else o)) for i, b in enumerate(blocks)]  # fmt: skip
    A = torch.nn.ModuleList([torch.nn.Linear(d, d) for _ in range(L - 1)]).cuda()
    for lin in A:
        torch.nn.init.zeros_(lin.weight)
        torch.nn.init.zeros_(lin.bias)
    opt = torch.optim.AdamW(A.parameters(), lr=args.lr, weight_decay=0.0)
    total = max(1, len(tr) // args.batch)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: min(1.0, (s + 1) / 50) * 0.5 * (1 + math.cos(math.pi * min(s, total) / total)),
    )

    def kl_terms(ids, translate: bool, grad: bool):
        """Per-layer KL(output || lens) for one batch; backward per layer when grad."""
        with torch.no_grad():
            out = model.model(input_ids=ids).last_hidden_state
            logp = torch.log_softmax(head(out).float(), -1)
            p = logp.exp()
        kls = []
        for i in range(L - 1):
            h = hs[i].detach().float()
            with torch.set_grad_enabled(grad):
                z = h + A[i](h) if translate else h
                lq = torch.log_softmax(head(norm(z.to(out.dtype))).float(), -1)
                kl = (p * (logp - lq)).sum(-1).mean()
                if grad:
                    kl.backward()
            kls.append(float(kl.detach()))
        return kls

    def evaluate():
        lens = [0.0] * (L - 1)
        tuned = [0.0] * (L - 1)
        for w in va:
            ids = torch.tensor([w], device="cuda")
            lens = [a + b for a, b in zip(lens, kl_terms(ids, False, False), strict=True)]
            tuned = [a + b for a, b in zip(tuned, kl_terms(ids, True, False), strict=True)]
        n = max(1, len(va))
        return [round(x / n, 4) for x in lens], [round(x / n, 4) for x in tuned]

    for step in range(total):
        batch = tr[step * args.batch : (step + 1) * args.batch]
        kls = kl_terms(torch.tensor(batch, device="cuda"), True, True)
        torch.nn.utils.clip_grad_norm_(A.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        sched.step()
        if step % 100 == 0:
            print(f"step {step}/{total} mean KL {sum(kls) / len(kls):.3f} "
                  f"first {kls[0]:.2f} mid {kls[L // 2]:.2f}", flush=True)  # fmt: skip
    lens_kl, tuned_kl = evaluate()
    for h in hooks:
        h.remove()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.save({"weight": torch.stack([lin.weight.detach().cpu() for lin in A]),
                "bias": torch.stack([lin.bias.detach().cpu() for lin in A]),
                "n_layers": L, "model": spec.key}, args.out / f"{spec.key}_lens.pt")  # fmt: skip
    info = {"model": spec.key, "n_layers": L, "train_windows": len(tr), "val_windows": len(va),
            "train_repos": len(tr_repos), "val_repos": len(val_repos), "seq": args.seq,
            "train_repo_names": tr_repos, "val_repo_names": val_repos,
            "steps": total, "val_kl_logit_lens": lens_kl, "val_kl_tuned_lens": tuned_kl}  # fmt: skip
    (args.out / f"{spec.key}_lens.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info))


def apply(args) -> None:
    import numpy as np
    import torch

    from rg5.study.mechanism import _read

    spec, _tok, model = _load(args.model)
    lens = torch.load(args.lens / f"{spec.key}_lens.pt")
    W, B = lens["weight"].cuda(), lens["bias"].cuda()  # [L-1, d, d], [L-1, d]
    norm, head = model.model.norm, model.lm_head
    f = next(p for p in sorted(args.replay.glob(f"{spec.key}.jsonl*")))
    rows = _read(f)
    R = np.load(args.replay / f"{spec.key}_resid.npy", mmap_mode="r")  # [N, L, d]
    if len(rows) != len(R):
        raise RuntimeError(f"{len(rows)} replay rows vs {len(R)} residuals")
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / f"{spec.key}.jsonl").open("w") as fh, torch.no_grad():
        for k, r in enumerate(rows):
            h = torch.tensor(np.asarray(R[k], dtype=np.float32), device="cuda")  # [L, d]
            z = h.clone()
            z[:-1] = h[:-1] + torch.einsum("lij,lj->li", W, h[:-1]) + B
            lp = torch.log_softmax(head(norm(z.to(head.weight.dtype))).float(), -1)
            t = r["token_id"]
            ranks = (lp > lp[:, t : t + 1]).sum(-1).tolist()
            fh.write(json.dumps({
                "case": r["case"], "role": r["role"], "gen_key": r["gen_key"], "token_id": t,
                "token": r.get("token"), "replay_agrees": r["replay_agrees"],
                "final_logprob": r["final_logprob"], "n_layers": len(ranks),
                "logit_first_top1_layer": r["first_top1_layer"],
                "logit_rank": r.get("lens_rank"), "logit_logprob": r.get("lens_logprob"),
                "tuned_first_top1_layer": first_stable_top1(ranks),
                "tuned_logprob": [round(float(x), 4) for x in lp[:, t]],
                "tuned_rank": ranks,
            }) + "\n")  # fmt: skip
    print(json.dumps({"model": spec.key, "rows": len(rows)}))


MEASURES = ("stable_top1", "first_top1", "first_p50")


def first_layer(r: dict, lens: str, measure: str) -> int | None | str:
    """Layer index for one token under a lens and a commitment measure ('na' if unavailable):
    stable_top1 = top-1 from here to the output; first_top1 = first layer at top-1;
    first_p50 = first layer where the token's probability reaches 0.5."""
    import math

    if measure == "stable_top1":
        return r[f"{lens}_first_top1_layer"]
    if measure == "first_top1":
        ranks = r.get(f"{lens}_rank")
        return "na" if ranks is None else next((i for i, x in enumerate(ranks) if x == 0), None)
    lps = r.get(f"{lens}_logprob")
    return "na" if lps is None else next((i for i, x in enumerate(lps) if x >= math.log(0.5)), None)


def pair_block(both: dict, cases: list[dict], keys: list) -> dict:
    """Error vs control relative depth per lens and measure over the paired cases `keys`."""
    import math

    from rg5.rq2.report import cluster_ci

    if not keys:
        return {"n": 0}
    g = [cases[k]["repo"] if k < len(cases) else str(k) for k in keys]
    res = {"n": len(keys)}

    def dep(k, role, lens, measure):
        r = both[k][role]
        f = first_layer(r, lens, measure)
        return float("nan") if f == "na" else depth(f, r["n_layers"])

    for lens in ("tuned", "logit"):
        res[lens] = {}
        for m in MEASURES:
            e = [dep(k, "error", lens, m) for k in keys]
            c = [dep(k, "control", lens, m) for k in keys]
            if all(math.isnan(x) for x in e):
                continue
            res[lens][m] = {"error_depth": cluster_ci(e, g), "control_depth": cluster_ci(c, g),
                            "error_minus_control": cluster_ci([a - b for a, b in zip(e, c, strict=True)], g)}  # fmt: skip
    for m in MEASURES:
        lead = [dep(k, role, "logit", m) - dep(k, role, "tuned", m)
                for k in keys for role in ("error", "control")]  # fmt: skip
        lead = [x for x in lead if not math.isnan(x)]
        if lead:
            res[f"tuned_lead_over_logit_{m}"] = round(sum(lead) / len(lead), 4)
    return res


def report(args) -> None:
    from collections import defaultdict

    from rg5.rq2.report import _rows

    by_model = defaultdict(list)
    for ln in args.cases.open():
        if ln.strip():
            c = json.loads(ln)
            by_model[c["model"]].append(c)
    out = {}
    for model, rows in _rows(args.rows).items():
        cases = by_model.get(model, [])
        pairs: dict = defaultdict(dict)
        for r in rows:
            if args.agree_only and not r["replay_agrees"]:
                continue
            pairs[r["case"]][r["role"]] = r
        both = {k: v for k, v in pairs.items() if "error" in v and "control" in v}

        res = {"all": pair_block(both, cases, list(both))}
        classes = defaultdict(list)
        for k in both:
            if k < len(cases):
                classes[cases[k].get("error_class") or "unknown"].append(k)
        res["by_error_class"] = {
            c: pair_block(both, cases, ks) for c, ks in sorted(classes.items()) if len(ks) >= 10
        }
        out[model] = res
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1))
    print(json.dumps(out)[:4000])


FIGURE_MODELS = (
    ("qwen25-coder-7b", "Qwen2.5-Coder-7B"),
    ("deepseek-coder-6.7b", "DeepSeek-Coder-6.7B"),
    ("codellama-7b", "CodeLlama-7B"),
    ("starcoder2-7b", "StarCoder2-7B"),
    ("llama31-8b", "Llama-3.1-8B"),
)


def layer_curves(rows: list[dict], role: str, lens: str):
    """Median rank and mean log-prob of the emitted token per layer, for one role and lens."""
    import numpy as np

    rr = [r for r in rows if r["role"] == role and r.get(f"{lens}_rank") is not None]
    rank = np.array([r[f"{lens}_rank"] for r in rr], float)
    lp = np.array([r[f"{lens}_logprob"] for r in rr], float)
    return np.median(rank, axis=0), lp.mean(axis=0), len(rr)


def figure(args) -> None:
    """One panel per model: median rank (top) and mean log-prob (bottom) of the emitted token
    per layer, error vs control, tuned lens (solid) vs logit lens (dotted)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    colour = {"error": "#c0392b", "control": "#2c7fb8"}
    fig, ax = plt.subplots(2, len(FIGURE_MODELS), figsize=(17, 6.4), sharex=True)
    for j, (key, name) in enumerate(FIGURE_MODELS):
        path = args.rows / f"{key}.jsonl"
        rows = [json.loads(ln) for ln in path.open() if ln.strip()] if path.exists() else []
        if not rows:
            ax[0, j].set_title(f"{name}\n(no rows)", fontsize=10)
            continue
        x = np.arange(rows[0]["n_layers"]) / (rows[0]["n_layers"] - 1)
        n_err = 0
        for role in ("error", "control"):
            for lens, style in (("tuned", "-"), ("logit", ":")):
                rank, lp, n = layer_curves(rows, role, lens)
                n_err = n if role == "error" else n_err
                label = f"{role}, {lens} lens" if j == 0 else None
                ax[0, j].plot(x, rank + 1, style, color=colour[role], lw=1.8, label=label)
                ax[1, j].plot(x, lp, style, color=colour[role], lw=1.8)
        ax[0, j].set_title(f"{name}\n(n={n_err} errors)", fontsize=10)
        ax[0, j].set_yscale("log")
        ax[1, j].set_xlabel("relative depth")
        for a in ax[:, j]:
            a.grid(alpha=0.3)
            a.set_xlim(0, 1)
    ax[0, 0].set_ylabel("median rank + 1 (log)")
    ax[1, 0].set_ylabel("mean log p(emitted token)")
    fig.legend(loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle(f"Emitted token per layer, wrong vs matched correct token ({args.split})")
    fig.tight_layout(rect=(0, 0.05, 1, 0.96))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(args.out.with_suffix(f".{ext}"), dpi=args.dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {args.out.with_suffix('.pdf')} and .png", flush=True)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m rg5.rq2.lens")
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--model", required=True)
    t.add_argument("--repos", type=Path, default=Path("study/repos.csv"))
    t.add_argument("--src", type=Path, required=True, help="dir of <owner__name>.tar checkouts")
    t.add_argument("--out", type=Path, required=True)
    t.add_argument("--train-repos", type=int, default=400)
    t.add_argument("--exclude", type=Path, help="CSV with repo,decision; decision=drop is skipped")
    t.add_argument("--val-repos", type=int, default=40)
    t.add_argument("--files-per-repo", type=int, default=4)
    t.add_argument("--seq", type=int, default=1024)
    t.add_argument("--batch", type=int, default=1)
    t.add_argument("--steps", type=int, default=2000)
    t.add_argument("--val-windows", type=int, default=100)
    t.add_argument("--lr", type=float, default=2e-4)
    t.add_argument("--seed", type=int, default=0)
    a = sub.add_parser("apply")
    a.add_argument("--model", required=True)
    a.add_argument("--lens", type=Path, required=True)
    a.add_argument("--replay", type=Path, required=True, help="rq1 replay dir (jsonl + _resid.npy)")
    a.add_argument("--out", type=Path, required=True)
    q = sub.add_parser("report")
    q.add_argument("--rows", type=Path, required=True)
    q.add_argument("--cases", type=Path, required=True, help="rq1 cases.jsonl of the split")
    q.add_argument("--out", type=Path, required=True)
    q.add_argument("--agree-only", action="store_true", help="tokens the replay reproduces")
    g = sub.add_parser("figure")
    g.add_argument("--rows", type=Path, required=True, help="apply output dir of one split")
    g.add_argument("--split", default="test")
    g.add_argument("--out", type=Path, required=True, help="output path; .pdf and .png written")
    g.add_argument("--dpi", type=int, default=200)
    args = p.parse_args(argv)
    {"train": train, "apply": apply, "report": report, "figure": figure}[args.cmd](args)


if __name__ == "__main__":
    main()
