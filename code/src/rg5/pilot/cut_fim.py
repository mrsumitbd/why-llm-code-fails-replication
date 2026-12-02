"""Cut FIM completions generated without a stop at the first special token, offline.

StarCoder2 ends a FIM middle with <file_sep> (or <|endoftext|>) and, with no stop token set,
goes on writing an invented next file until max_new_tokens. Under greedy decoding the tokens
before the stop are exactly what a run with `stop_token_ids` would have produced, so cutting
the saved token_ids (and their logprobs) there is equivalent to re-running with the stop.

    python -m rg5.pilot.cut_fim --tokenizer tokenizer.json \
        --src pilot/generations/starcoder2-7b-fim.jsonl.gz --out runs/generations/starcoder2-7b/fim.jsonl
"""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path


def special_ids(tokenizer_json: Path) -> set[int]:
    data = json.loads(tokenizer_json.read_text())
    return {t["id"] for t in data["added_tokens"] if t.get("special")}


def cut(rec: dict, specials: set[int], decode) -> dict:
    ids = rec["token_ids"]
    k = next((i for i, t in enumerate(ids) if t in specials), None)
    if k is None:
        return rec
    return {
        **rec,
        "token_ids": ids[:k],
        "token_logprobs": rec["token_logprobs"][:k],
        "top_logprobs": rec["top_logprobs"][:k],
        "completion": decode(ids[:k]),
        "finish_reason": "stop",
        "stop_token_id": ids[k],
        "cut_offline": True,
    }


def main(argv: list[str] | None = None) -> None:
    from tokenizers import Tokenizer

    p = argparse.ArgumentParser(prog="python -m rg5.pilot.cut_fim")
    p.add_argument("--tokenizer", type=Path, required=True, help="the model's tokenizer.json")
    p.add_argument("--src", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)
    tok = Tokenizer.from_file(str(args.tokenizer))
    specials = special_ids(args.tokenizer)
    opener = gzip.open if args.src.suffix == ".gz" else open
    args.out.parent.mkdir(parents=True, exist_ok=True)
    n = n_cut = 0
    with opener(args.src, "rt") as f, args.out.open("w") as out:
        for line in f:
            r = cut(
                json.loads(line), specials, lambda ids: tok.decode(ids, skip_special_tokens=True)
            )
            n += 1
            n_cut += bool(r.get("cut_offline"))
            out.write(json.dumps(r) + "\n")
    print(f"{n} records, {n_cut} cut at a special token -> {args.out}")


if __name__ == "__main__":
    main()
