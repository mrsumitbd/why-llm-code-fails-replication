"""RQ5 case A: turn labelled imports (rg5.rq5.imports) into rg5.rq1.replay cases.

One case per imported module name (relative imports left out): the analysed token is the
module name's first token, read at the position before it, exactly as RQ1 reads an error
token. The replay keeps `exception` and `error_class`, so the label travels as
exception = "rq5:<label>" and error_class = "project" (imports a project symbol),
"placeholder" (your_module, ...) or "library".

    python -m rg5.rq5.cases --imports $RG5_WORK/rq5/imports_dev.jsonl \
        --out $RG5_WORK/rq5/cases_dev.jsonl
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m rg5.rq5.cases")
    p.add_argument("--imports", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    n, seen = 0, set()
    with a.out.open("w") as f:
        for ln in a.imports.open():
            r = json.loads(ln)
            # first occurrence of a module per generation: repeats copy the first decision
            # (repetition loops write the same import hundreds of times)
            if r["label"] == "relative" or (r["gen_key"], r["module"]) in seen:
                continue
            seen.add((r["gen_key"], r["module"]))
            kind = "project" if r["project_symbols"] else "placeholder" if r["placeholder"] else "library"
            f.write(json.dumps({
                "model": r["model"], "gen_key": r["gen_key"], "target_id": r["target_id"],
                "repo": r["repo"], "granularity": r["granularity"], "part": None,
                "char_start": r["char_offset"], "char_end": r["char_offset"] + len(r["module"]),
                "token_text": r["module"], "kind": "module", "track": "rq5_import",
                "exception": f"rq5:{r['label']}", "error_class": kind, "control": None,
            }) + "\n")  # fmt: skip
            n += 1
    print(f"{n} cases -> {a.out}")


if __name__ == "__main__":
    main()
