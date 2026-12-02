"""Pilot analyses added on 2026-11-11 (accepted with Sumit): outcome taxonomy with
truncation as its own outcome, where runtime errors are raised (three-way split), the
syntax-error breakdown, and StarCoder2 left-to-right vs fill-in-the-middle on the same
targets (prompt format within one model).

    python -m rg5.pilot.additions --evals runs/evaluations/evaluations.jsonl \
        --targets pilot/targets.jsonl.gz --gens runs/generations \
        --leftright runs/legacy/evaluations-starcoder2-leftright.jsonl --out runs/pilot
"""

from __future__ import annotations

import argparse
import gzip
import json
import textwrap
from collections import Counter
from pathlib import Path

MODELS = ["qwen25-coder-7b", "deepseek-coder-6.7b", "codellama-7b", "llama31-8b", "starcoder2-7b"]


def _rows(path: Path) -> list[dict]:
    op = gzip.open if path.suffix == ".gz" else open
    with op(path, "rt") as f:
        return [json.loads(ln) for ln in f if ln.strip()]


def outcome(r: dict, syntax_kind: dict[str, str]) -> str:
    """One outcome per evaluation; truncation first, since a cut-off target is not a test of
    the model's code."""
    if r.get("truncated"):  # cut off mid-code; a loop after a complete target is harmless
        return "repetition_loop" if r.get("repetition_loop") else "truncated"
    o = r["outcome"]
    if o == "pass":
        return "pass"
    if o == "syntax_error":
        return f"syntax:{syntax_kind.get(r['gen_key'], 'genuine')}"
    if o != "test_fail":
        return o  # timeout, no_target
    if r.get("exception") == "AssertionError":
        return "wrong_behaviour"
    if r.get("raised_in_generated"):
        return "runtime:raised_in_generated"
    if r.get("in_generated_code"):
        return "runtime:deeper_via_generated"
    return "runtime:outside_generated"


def syntax_kinds(evals, targets, gens) -> dict[str, str]:
    from rg5 import models
    from rg5.evaluate import candidate_code, code_from_output
    from rg5.rq1.locate import _is_prose

    out = {}
    for r in evals:
        if r["outcome"] != "syntax_error" or r.get("truncated"):
            continue
        g, t = gens[r["gen_key"]], targets[r["target_id"]]
        instruct = models.get(r["model"]).instruct
        code, _ = candidate_code(t, g, instruct, g.get("prompt_format") == "fim")
        code = textwrap.dedent(code if code is not None else code_from_output(g["completion"]))
        out[r["gen_key"]] = "prose_answer" if _is_prose(code) else "genuine"
    return out


def mcnemar_exact(b: int, c: int) -> float:
    from scipy.stats import binomtest

    return binomtest(b, b + c, 0.5).pvalue if b + c else 1.0


def main(argv: list[str] | None = None) -> None:
    from rg5.rq1.locate import load_gens

    p = argparse.ArgumentParser(prog="python -m rg5.pilot.additions")
    p.add_argument("--evals", type=Path, required=True)
    p.add_argument("--targets", type=Path, required=True)
    p.add_argument("--gens", type=Path, required=True)
    p.add_argument("--leftright", type=Path)
    p.add_argument("--excluded", type=Path, default=Path("pilot/oracle_excluded.csv"))
    p.add_argument("--out", type=Path, default=Path("runs/pilot"))
    p.add_argument("--all-budgets", dest="latest_budget", action="store_false",
                   help="keep every run (default: per target, the run with the largest budget)")  # fmt: skip
    args = p.parse_args(argv)

    excluded = {ln.split(",")[0] for ln in args.excluded.read_text().splitlines()[1:]}
    targets = {t["target_id"]: t for t in _rows(args.targets)}
    evals = [r for r in _rows(args.evals) if r["target_id"] not in excluded]
    gens = load_gens(args.gens)
    if args.latest_budget:  # one record per (model, target): the run with the largest budget
        best: dict = {}
        for r in evals:
            k = (r["model"], r["target_id"])
            budget = gens[r["gen_key"]]["decoding"]["max_new_tokens"]
            if k not in best or budget > best[k][0]:
                best[k] = (budget, r)
        evals = [r for _, r in best.values()]
    sk = syntax_kinds(evals, targets, gens)
    lines = ["# Pilot additions (2026-11-11)", ""]

    # 1. outcome taxonomy per model
    cats = ["pass", "wrong_behaviour", "runtime:raised_in_generated",
            "runtime:deeper_via_generated", "runtime:outside_generated", "syntax:genuine",
            "syntax:prose_answer", "repetition_loop", "truncated", "timeout", "no_target"]  # fmt: skip
    counts = {m: Counter(outcome(r, sk) for r in evals if r["model"] == m) for m in MODELS}
    lines += ["## Outcomes per model (counts; truncated = target cut off mid-code)", "",
              "| outcome | " + " | ".join(MODELS) + " | all |",
              "|---|" + "---|" * (len(MODELS) + 1)]  # fmt: skip
    for c in cats:
        row = [counts[m][c] for m in MODELS]
        lines.append(f"| {c} | " + " | ".join(map(str, row)) + f" | {sum(row)} |")
    lines.append("")

    # 2. pass rate on all targets vs on targets no model truncated (common budget subset)
    trunc_targets = {r["target_id"] for r in evals if r.get("truncated")}
    lines += ["## Pass rate: all targets vs targets that no model truncated", "",
              "| model | all | common subset | n subset |", "|---|---|---|---|"]  # fmt: skip
    for m in MODELS:
        rs = [r for r in evals if r["model"] == m]
        sub = [r for r in rs if r["target_id"] not in trunc_targets]
        pa = 100 * sum(r["outcome"] == "pass" for r in rs) / len(rs)
        ps = 100 * sum(r["outcome"] == "pass" for r in sub) / len(sub)
        lines.append(f"| {m} | {pa:.1f}% | {ps:.1f}% | {len(sub)} |")
    lines.append("")

    # 3. StarCoder2: left-to-right vs fill-in-the-middle, same targets (paired)
    if args.leftright and args.leftright.exists():
        lr = {r["target_id"]: r for r in _rows(args.leftright) if r["target_id"] not in excluded}
        fim = {r["target_id"]: r for r in evals if r["model"] == "starcoder2-7b"}
        lines += ["## StarCoder2: left-to-right vs fill-in-the-middle (same targets)", "",
                  "| granularity | n | left-to-right | FIM | only L2R passes | only FIM passes | exact McNemar p |",
                  "|---|---|---|---|---|---|---|"]  # fmt: skip
        for gran in ("function", "class", "all"):
            ids = [t for t in lr.keys() & fim.keys()
                   if gran == "all" or (targets[t]["granularity"] == "class") == (gran == "class")]  # fmt: skip
            a = [lr[t]["outcome"] == "pass" for t in ids]
            b = [fim[t]["outcome"] == "pass" for t in ids]
            only_a = sum(x and not y for x, y in zip(a, b))
            only_b = sum(y and not x for x, y in zip(a, b))
            lines.append(
                f"| {gran} | {len(ids)} | {100 * sum(a) / len(ids):.1f}% | "
                f"{100 * sum(b) / len(ids):.1f}% | {only_a} | {only_b} | "
                f"{mcnemar_exact(only_a, only_b):.2g} |"
            )
        lines.append("")

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "additions.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
