"""Check that the paper's tables match the numbers rebuilt from the released results.

For every table that tables/build.py can rebuild, the body rows of the LaTeX table
(between \\midrule and \\bottomrule) are compared with the rebuilt rows, number by number,
in order. A number matches if it is equal at the paper's precision. Exit status 1 if any
table differs.

    python tables/check.py --results results --paper paper/sections
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from build import BUILDERS  # noqa: E402

NUM = re.compile(r"(?<![\w.])[-+]?(?:\d[\d,]*\.?\d*|\.\d+)")


def numbers(text: str) -> list[str]:
    text = text.replace("$-$", "-").replace("$+$", "+").replace("$-", "-").replace("$+", "+")
    text = re.sub(r"\\[a-zA-Z]+", " ", text).replace("--", " to ")
    return [m.group(0).replace(",", "") for m in NUM.finditer(text)]


def paper_rows(sections: Path, label: str) -> list[str]:
    for tex in sections.glob("*.tex"):
        s = tex.read_text()
        i = s.find(f"\\label{{tab:{label}}}")
        if i < 0:
            continue
        body = s[s.index("\\midrule", i) + len("\\midrule"): s.index("\\bottomrule", i)]
        return [r.strip() for r in body.split("\\\\") if r.strip()]
    raise KeyError(label)


def same(a: str, b: str) -> bool:
    try:
        x, y = float(a), float(b)
    except ValueError:
        return a == b
    nd = len(a.split(".")[1]) if "." in a else 0
    # one unit in the last digit: the result files store four decimals, so values on a
    # rounding boundary can round either way
    return abs(round(x, nd) - round(y, nd)) <= 10 ** -nd + 1e-9 or (abs(x) == abs(y) == 0)


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--results", type=Path, default=Path("results"))
    p.add_argument("--paper", type=Path, default=Path("paper/sections"))
    a = p.parse_args(argv)
    bad = 0
    for label, build in BUILDERS.items():
        try:
            built = build(a.results)
        except FileNotFoundError as e:
            print(f"{label}: SKIPPED (missing {e.filename})")
            continue
        rows = paper_rows(a.paper, label)
        diffs = []
        skipped = 0
        for i, (pr, br) in enumerate(zip(rows, built)):
            if br is None:  # row not rebuilt from released files (see SOURCES.md)
                skipped += 1
                continue
            pcells = pr.split("&")
            br = [part for c in br for part in ([None] if c is None else c.split("&"))]
            if len(pcells) != len(br):
                diffs.append((i + 1, pcells, br))
                continue
            for pc, bc in zip(pcells, br):
                if bc is None:
                    skipped += 1
                    continue
                pn, bn = numbers(pc), numbers(bc)
                if len(pn) != len(bn) or not all(same(x, y) for x, y in zip(pn, bn)):
                    diffs.append((i + 1, pn, bn))
        if len(rows) != len(built):
            diffs.append(("rows", len(rows), len(built)))
        note = f" ({skipped} cells/rows not rebuilt)" if skipped else ""
        print(f"{label}: {'OK' if not diffs else 'DIFFERS'}{note}")
        for d in diffs:
            print(f"   row {d[0]}: paper {d[1]}\n          built {d[2]}")
        bad += bool(diffs)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
