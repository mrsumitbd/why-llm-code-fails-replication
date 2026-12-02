"""RQ3 fix/break attribution on free generation.

For every target whose test outcome changes between the file-only generation (C0) and a
context condition C (fail -> pass: "fix"; pass -> fail: "break"), plus an equal-size sample
of targets where the code changed but the outcome did not ("neutral"), find the first
generated token where C's greedy output leaves C0's. That divergence point becomes a
same-token case: teacher-force C0's prefix under the "none", C and matched-noise prompts and
ask which prompt parts push from C0's token (emitted) to C's token (reference_id). The rows
come from rg5.rq3.sametoken run, so the same source attribution, knockout, lens and patching
apply.

Also recorded, without a model: whether the line C wrote at the divergence occurs verbatim
in one of C's segments (copied_from), i.e. whether the change looks like copying.

    python -m rg5.rq3.fixattr prep --model qwen25-coder-7b --split test \
        --targets study/targets_test.jsonl --base-gens $RG5_WORK/study/generations \
        --cond-gens $RG5_WORK/rq3/generations --base-evals $RG5_WORK/study/evals/test.jsonl \
        --cond-evals $RG5_WORK/rq3/evals/targets_test --contexts $RG5_WORK/rq3/contexts_test.jsonl \
        --out $RG5_WORK/rq3/test/fixattr
then, per condition C (k = number of segments in C):
    python -m rg5.rq3.sametoken run --model ... --cases .../fixattr/<model>/<C>.jsonl \
        --conditions none,C,noisek --out .../fixattr/<model>/<C>_rows ...
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

NEUTRAL_PER_CHANGE = 1.0


def outcomes(path: Path, model: str, cond: str | None = None) -> dict[str, str]:
    files = sorted(path.glob("*.jsonl")) if path.is_dir() else [path]
    out = {}
    for f in files:
        for ln in f.open():
            r = json.loads(ln)
            if r["model"] != model:
                continue
            if cond is not None and r.get("condition") != cond:
                continue
            out[r["target_id"]] = r["outcome"]
    return out


def gens_by_target(root: Path, model: str) -> dict[str, dict]:
    from rg5.rq1.locate import load_gens

    return {g["target_id"]: g for g in load_gens(root).values() if g.get("model") == model}


def divergence(tok, a: dict, b: dict):
    """(part, token index, C0 token id, C token id) of the first differing generated token,
    or None if the generations are token-identical."""
    pa = a.get("parts") or [a]
    pb = b.get("parts") or [b]
    for k, (x, y) in enumerate(zip(pa, pb)):
        ia, ib = x.get("token_ids") or [], y.get("token_ids") or []
        n = min(len(ia), len(ib))
        j = next((i for i in range(n) if ia[i] != ib[i]), None)
        if j is None and len(ia) != len(ib):
            j = n
        if j is None:
            continue
        if j >= len(ia) or j >= len(ib):
            return None  # one side just stopped earlier; no token pair to compare
        return (None if "parts" not in a else k), j, ia[j], ib[j], x, y
    return None


def line_at(text: str, char: int) -> str:
    s = text.rfind("\n", 0, char) + 1
    e = text.find("\n", char)
    return text[s : (len(text) if e < 0 else e)].strip()


def prep(args) -> None:
    from transformers import AutoTokenizer

    from rg5 import models
    from rg5.rq3.prompts import COMBOS, CONTROLS, parts_of

    spec, rev = models.get(args.model), models.pinned_revision(args.model)
    tok = AutoTokenizer.from_pretrained(spec.hf_id, revision=rev)
    targets = {json.loads(ln)["target_id"] for ln in args.targets.open()}
    segs = {}
    for ln in args.contexts.open():
        r = json.loads(ln)
        segs[r["target_id"]] = r.get("segments", {})
    base = gens_by_target(args.base_gens, spec.key)
    base_out = outcomes(args.base_evals, spec.key)
    rng = random.Random(0)
    out_dir = args.out / spec.key
    out_dir.mkdir(parents=True, exist_ok=True)
    stats = {}
    for cond in [*COMBOS, *CONTROLS]:
        cdir = args.cond_gens / cond
        if not (cdir / spec.key).exists():
            continue
        cg = gens_by_target(cdir, spec.key)
        co = outcomes(args.cond_evals, spec.key, cond)
        groups = defaultdict(list)
        for tid in sorted(targets & cg.keys() & base.keys() & co.keys() & base_out.keys()):
            g0, g1 = base[tid], cg[tid]
            if g1.get("context_scale", 1.0) < 1.0:
                continue  # prompt was shortened; the same-token run inserts full segments
            p0, p1 = base_out[tid] == "pass", co[tid] == "pass"
            d = divergence(tok, g0, g1)
            if d is None:
                groups["identical"].append(tid)
                continue
            part, j, e_id, r_id, x, y = d
            kind = "fix" if (not p0 and p1) else "break" if (p0 and not p1) else "neutral"
            text0 = tok.decode(x["token_ids"][:j], skip_special_tokens=True)
            text1 = tok.decode(y["token_ids"], skip_special_tokens=True)
            c1 = len(tok.decode(y["token_ids"][:j], skip_special_tokens=True))
            ln1 = line_at(text1, c1)
            names = parts_of(cond)[0] if not cond.startswith("noise") else ["noise"]
            copied = [s for s in names if len(ln1) >= 12 and ln1 in segs.get(tid, {}).get(s, "")]
            groups[kind].append({
                "model": spec.key, "target_id": tid, "gen_key": g0["gen_key"],
                "cond_gen_key": g1["gen_key"], "condition": cond, "part": part,
                "char_start": len(text0), "char_end": len(text0) + 1,
                "token_text": tok.decode([e_id]), "reference": tok.decode([r_id]),
                "reference_id": r_id, "track": "fixattr", "error_class": kind,
                "outcome_none": base_out[tid], "outcome_cond": co[tid],
                "cond_line": ln1, "copied_from": copied,
            })  # fmt: skip
        changed = len(groups["fix"]) + len(groups["break"])
        neutral = groups["neutral"]
        rng.shuffle(neutral)
        keep = groups["fix"] + groups["break"] + neutral[: int(changed * NEUTRAL_PER_CHANGE)]
        with (out_dir / f"{cond}.jsonl").open("w") as f:
            for c in keep:
                f.write(json.dumps(c) + "\n")
        stats[cond] = {k: len(v) for k, v in groups.items()}
        print(cond, stats[cond], flush=True)
    (out_dir / "stats.json").write_text(json.dumps(stats, indent=1))


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m rg5.rq3.fixattr")
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("prep")
    a.add_argument("--model", required=True)
    a.add_argument("--targets", type=Path, required=True)
    a.add_argument("--base-gens", type=Path, required=True)
    a.add_argument("--cond-gens", type=Path, required=True)
    a.add_argument("--base-evals", type=Path, required=True)
    a.add_argument("--cond-evals", type=Path, required=True)
    a.add_argument("--contexts", type=Path, required=True)
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--split", default="test")
    args = p.parse_args(argv)
    prep(args)


if __name__ == "__main__":
    main()
