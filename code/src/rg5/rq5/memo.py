"""RQ5 case B: which generated tokens reproduce public training code verbatim?

A generated token is memorised when it lies in a window of W consecutive StarCoder2 tokens
that occurs verbatim in The Stack (dedup, Python; StarCoder2's public training data is
The Stack v2, of which v1 is a near-subset) and that does not occur in the generation's own
prompt (copying from the context is not memorisation). W = 50 follows Carlini et al.
(ICLR 2023); W = 32 (Biderman et al., NeurIPS 2023) is the sensitivity setting. The same
check is run on each target's original (2026) code, which the study design assumes cannot
have been memorised.

Exact matching by hashing: every W-window of the generations (and of the original code)
goes into a sorted array of 64-bit polynomial hashes; each corpus file is tokenized and
its windows are looked up in that array. With ~10^7 query windows and ~10^10 corpus
windows the expected number of false hits is ~10^-2.

    python -m rg5.rq5.memo queries --gens DIR [DIR ...] --targets T.jsonl [...] \
        --model starcoder2-7b --out q.npz            # (Virya/Narval: needs the tokenizer)
    python -m rg5.rq5.memo scan --queries q.npz --tokenizer tokenizer.json \
        --parquet data-00000-of-00144.parquet --out hits/00000.json   # (Speed, one task per file)
    python -m rg5.rq5.memo label --queries q.npz --hits hits/ --out memo_labels.jsonl
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

WINDOWS = (32, 50)
BASE = 1_000_003  # odd, so invertible mod 2^64


def window_hashes(ids, w: int):
    """64-bit polynomial hash of every length-w window (wrap-around arithmetic)."""
    import numpy as np

    t = np.asarray(ids, dtype=np.uint64) + np.uint64(1)
    n = len(t)
    if n < w:
        return np.zeros(0, dtype=np.uint64)
    with np.errstate(over="ignore"):
        pw = np.ones(n + 1, dtype=np.uint64)
        pw[1:] = np.cumprod(np.full(n, BASE, dtype=np.uint64))
        inv = np.ones(n + 1, dtype=np.uint64)
        binv = np.uint64(pow(BASE, -1, 2**64))
        inv[1:] = np.cumprod(np.full(n, binv, dtype=np.uint64))
        H = np.zeros(n + 1, dtype=np.uint64)
        H[1:] = np.cumsum(t * pw[:n])
        return (H[w:] - H[: n - w + 1]) * inv[: n - w + 1]


def _sequences(gens_dirs, target_ids, model):
    """(gen_key, condition, part, prompt, token_ids) for every generation of the model."""
    from rg5.study.evaluate import generations

    for g in generations([Path(d) for d in gens_dirs], target_ids):
        if g.get("model") != model:
            continue
        for k, part in enumerate(g.get("parts") or [None]):
            src = part if part is not None else g
            if not src.get("token_ids") or not src.get("prompt"):
                continue  # e.g. a class part that was never generated
            yield g["gen_key"], g["target_id"], g["repo"], g.get("condition"), (k if part is not None else None), src["prompt"], src["token_ids"]


def queries(a) -> None:
    import numpy as np
    from transformers import AutoTokenizer

    from rg5 import models

    spec = models.get(a.model)
    tok = AutoTokenizer.from_pretrained(spec.hf_id, revision=models.pinned_revision(a.model))
    targets = {}
    for p in a.targets:
        for ln in open(p):
            t = json.loads(ln)
            targets[t["target_id"]] = t
    seqs, hashes = [], {w: [] for w in WINDOWS}
    owner = {w: [] for w in WINDOWS}  # sequence index per window
    pos = {w: [] for w in WINDOWS}

    def add(meta, ids, exclude):
        i = len(seqs)
        seqs.append({**meta, "n_tokens": len(ids)})
        for w in WINDOWS:
            h = window_hashes(ids, w)
            keep = ~np.isin(h, exclude[w]) if len(exclude[w]) else np.ones(len(h), bool)
            hashes[w].append(h)
            owner[w].append(np.full(len(h), i, dtype=np.int32))
            pos[w].append(np.where(keep, np.arange(len(h)), -1).astype(np.int32))  # -1 = in prompt

    for gk, tid, repo, cond, part, prompt, ids in _sequences(a.gens, set(targets), a.model):
        pids = tok(prompt, add_special_tokens=False).input_ids
        excl = {w: window_hashes(pids, w) for w in WINDOWS}
        add({"kind": "generation", "gen_key": gk, "target_id": tid, "repo": repo, "condition": cond, "part": part}, ids, excl)
    for tid, t in targets.items():
        ids = tok(t["ground_truth"], add_special_tokens=False).input_ids
        add({"kind": "original", "target_id": tid, "repo": t["repo"]}, ids, {w: np.zeros(0, np.uint64) for w in WINDOWS})
    out = {"seqs": np.array([json.dumps(s) for s in seqs])}
    for w in WINDOWS:
        out[f"h{w}"] = np.concatenate(hashes[w])
        out[f"seq{w}"] = np.concatenate(owner[w])
        out[f"pos{w}"] = np.concatenate(pos[w])
        out[f"u{w}"] = np.unique(out[f"h{w}"][out[f"pos{w}"] >= 0])
    np.savez(a.out, **out)
    print(json.dumps({"sequences": len(seqs), **{f"windows{w}": int(len(out[f'u{w}'])) for w in WINDOWS}}))


def scan(a) -> None:
    import numpy as np
    import pyarrow.parquet as pq
    from tokenizers import Tokenizer

    q = np.load(a.queries)
    U = {w: q[f"u{w}"] for w in WINDOWS}
    tok = Tokenizer.from_file(str(a.tokenizer))
    hits = {w: {} for w in WINDOWS}
    n_docs = n_tok = 0
    pf = pq.ParquetFile(a.parquet)
    for batch in pf.iter_batches(batch_size=2000, columns=["content", "max_stars_repo_name", "max_stars_repo_path"]):
        d = batch.to_pydict()
        encs = tok.encode_batch(d["content"], add_special_tokens=False)
        for j, e in enumerate(encs):
            ids = e.ids
            n_docs += 1
            n_tok += len(ids)
            for w in WINDOWS:
                h = window_hashes(ids, w)
                if not len(h):
                    continue
                i = np.searchsorted(U[w], h)
                i[i >= len(U[w])] = 0
                m = U[w][i] == h
                for x in np.unique(h[m]):
                    k = str(int(x))
                    if k not in hits[w]:
                        hits[w][k] = [0, f"{d['max_stars_repo_name'][j]}/{d['max_stars_repo_path'][j]}"]
                    hits[w][k][0] += 1
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({"file": Path(a.parquet).name, "docs": n_docs, "tokens": n_tok,
                                 "hits": {str(w): hits[w] for w in WINDOWS}}))  # fmt: skip
    print(json.dumps({"file": Path(a.parquet).name, "docs": n_docs, "tokens": n_tok,
                      **{f"hits{w}": len(hits[w]) for w in WINDOWS}}))  # fmt: skip


def label(a) -> None:
    """Per sequence: memorised token mask (any matched window covers the token), spans, and
    one corpus file that contains each span."""
    import numpy as np

    q = np.load(a.queries)
    seqs = [json.loads(s) for s in q["seqs"]]
    found = {w: {} for w in WINDOWS}
    files = sorted(a.hits.glob("*.json"))
    n_docs = n_tok = 0
    for f in files:
        r = json.loads(f.read_text())
        n_docs += r["docs"]
        n_tok += r["tokens"]
        for w in WINDOWS:
            for k, (c, ex) in r["hits"][str(w)].items():
                if k in found[w]:
                    found[w][k][0] += c
                else:
                    found[w][k] = [c, ex]
    with a.out.open("w") as fh:
        for w in WINDOWS:
            h, sq, ps = q[f"h{w}"], q[f"seq{w}"], q[f"pos{w}"]
            keys = np.array([int(k) for k in found[w]], dtype=np.uint64)
            m = np.isin(h, keys) & (ps >= 0)
            mask: dict[int, np.ndarray] = {}
            example: dict[int, str] = {}
            for i, p, x in zip(sq[m], ps[m], h[m]):
                i = int(i)
                if i not in mask:
                    mask[i] = np.zeros(seqs[i]["n_tokens"], bool)
                    example[i] = found[w][str(int(x))][1]
                mask[i][p : p + w] = True
            for i, s in enumerate(seqs):
                mm = mask.get(i)
                fh.write(json.dumps({**s, "window": w, "n_memorised": int(mm.sum()) if mm is not None else 0,
                                     "memorised_idx": np.flatnonzero(mm).tolist() if mm is not None else [],
                                     "example_file": example.get(i)}) + "\n")  # fmt: skip
    print(json.dumps({"corpus_files": len(files), "docs": n_docs, "tokens": n_tok}))


def cases(a) -> None:
    """rg5.rq1.replay cases for the StarCoder2 readout: in every generated sequence with a
    memorised span (window --window), up to --per memorised tokens and up to --per composed
    tokens (outside every matched window of either size, so negatives are clean), seeded."""
    import random

    from transformers import AutoTokenizer

    from rg5 import models
    from rg5.rq1.locate import load_gens

    spec = models.get(a.model)
    tok = AutoTokenizer.from_pretrained(spec.hf_id, revision=models.pinned_revision(a.model))
    rows = [json.loads(ln) for ln in a.labels.open()]
    gens = {}
    for d in a.gens:
        gens.update(load_gens(Path(d)))
    covered: dict = {}
    for r in rows:
        if r["kind"] == "generation":
            covered.setdefault((r["gen_key"], r["part"]), set()).update(r["memorised_idx"])
    rng = random.Random(0)
    n = 0
    with a.out.open("w") as f:
        for r in rows:
            if r["kind"] != "generation" or r["window"] != a.window or not r["n_memorised"]:
                continue
            g = gens[r["gen_key"]]
            src = g["parts"][r["part"]] if r["part"] is not None else g
            ids = src["token_ids"]
            mem = sorted(r["memorised_idx"])
            comp = [i for i in range(1, len(ids)) if i not in covered[(r["gen_key"], r["part"])]]
            picks = [("memorised", i) for i in rng.sample(mem, min(a.per, len(mem)))]
            picks += [("composed", i) for i in rng.sample(comp, min(a.per, len(comp)))]
            for lab, i in picks:
                cs = len(tok.decode(ids[:i], skip_special_tokens=True))
                f.write(json.dumps({
                    "model": spec.key, "gen_key": r["gen_key"], "target_id": r["target_id"], "repo": r["repo"],
                    "part": r["part"], "char_start": cs, "char_end": cs + 1, "token_text": tok.decode([ids[i]]),
                    "kind": "token", "track": "rq5_memo", "exception": f"rq5:{lab}",
                    "error_class": r["condition"], "control": None,
                }) + "\n")  # fmt: skip
                n += 1
    print(f"{n} cases -> {a.out}")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m rg5.rq5.memo")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("queries")
    s.add_argument("--gens", nargs="+", required=True)
    s.add_argument("--targets", type=Path, nargs="+", required=True)
    s.add_argument("--model", default="starcoder2-7b")
    s.add_argument("--out", type=Path, required=True)
    s = sub.add_parser("scan")
    s.add_argument("--queries", type=Path, required=True)
    s.add_argument("--tokenizer", type=Path, required=True)
    s.add_argument("--parquet", type=Path, required=True)
    s.add_argument("--out", type=Path, required=True)
    s = sub.add_parser("label")
    s.add_argument("--queries", type=Path, required=True)
    s.add_argument("--hits", type=Path, required=True)
    s.add_argument("--out", type=Path, required=True)
    s = sub.add_parser("cases")
    s.add_argument("--labels", type=Path, required=True)
    s.add_argument("--gens", nargs="+", required=True)
    s.add_argument("--model", default="starcoder2-7b")
    s.add_argument("--window", type=int, default=50)
    s.add_argument("--per", type=int, default=5)
    s.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    {"queries": queries, "scan": scan, "label": label, "cases": cases}[a.cmd](a)


if __name__ == "__main__":
    main()
