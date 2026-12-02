"""RQ1 step 1: find the generated token behind each failure, and a matched control token from
a passing generation of the same model. Two tracks (decided 2026-11-11):

- token track: failures that point at a generated token. Runtime errors raised in a
  generated line (wrong name, wrong call, wrong value) and genuine syntax errors (complete
  generations only; the parser gives the position). Error class: name | call | value |
  syntax.
- divergence track: failures with no token to blame (AssertionError, and errors raised
  outside the generated lines). The token analysed is the first generated token where the
  code departs from the original implementation; controls are first divergences of passing
  generations. Weaker evidence, reported separately.

Truncated generations (finish_reason "length"), timeouts and missing targets are counted,
not analysed.

For a failing evaluation the traceback's deepest frame inside the generated lines gives the
line; pytest's `^^^` markers under that frame give the expression; the exception message
gives the name (the missing attribute, the unexpected keyword, the called function). The
focus token is located in the model's raw completion (or, for StarCoder2 classes, in the
per-method part that wrote the line) as a character span. Character spans are mapped to
token positions at replay time with the model's own tokenizer.

    python -m rg5.rq1.locate --evals runs/evaluations/evaluations.jsonl \
        --targets data/pilot/targets.jsonl --gens runs/generations --out runs/rq1
"""

from __future__ import annotations

import argparse
import ast
import difflib
import gzip
import io
import json
import keyword
import random
import re
import textwrap
import tokenize
from collections import defaultdict
from pathlib import Path

RQ1 = ("AttributeError", "TypeError")  # the original scope; see error_class for the rest
NAME_ERRORS = ("AttributeError", "NameError", "UnboundLocalError", "ImportError",
               "ModuleNotFoundError")  # fmt: skip
DIVERGENCE = ("AssertionError",)


def error_class(exc: str | None) -> str:
    if exc == "SyntaxError":
        return "syntax"
    if exc in NAME_ERRORS:
        return "name"
    if exc == "TypeError":
        return "call"
    if exc in DIVERGENCE:
        return "behaviour"
    return "value"


FRAME = re.compile(r"^(\S+\.py):(\d+): ", re.MULTILINE)
SEP = re.compile(r"^_( _)+ *$", re.MULTILINE)


# ------------------------------------------------------------------ traceback parsing


def frames(tb: str) -> list[dict]:
    """Split a pytest long traceback into frames: file, line, and the column span the
    `^^^` markers point at on the `>` line (None when pytest printed no markers)."""
    out = []
    for block in SEP.split(tb):
        if not block or not block.strip(" _\n"):
            continue
        locs = list(FRAME.finditer(block))
        if not locs:
            continue
        loc = locs[-1]
        lines = block[: loc.start()].splitlines()
        span = None
        for k, ln in enumerate(lines):
            if ln.startswith(">") and k + 1 < len(lines) and set(lines[k + 1].strip()) == {"^"}:
                carets = lines[k + 1]
                a = len(carets) - len(carets.lstrip())
                span = (ln, a, len(carets.rstrip()))
        out.append({"file": loc.group(1), "line": int(loc.group(2)), "span": span})
    return out


def _gen_col(printed: str, a: int, b: int, src_line: str) -> tuple[int, int] | None:
    """Columns of the caret span in the original source line."""
    body = src_line.strip()
    if not body:
        return None
    pos = printed.find(body)
    if pos < 0:
        return None
    shift = pos - (len(src_line) - len(src_line.lstrip()))
    return a - shift, b - shift


IDENT = r"[A-Za-z_][A-Za-z0-9_]*"


def focus(exc: str, msg: str, text: str, a: int, b: int) -> tuple[str, int, int]:
    """(kind, start, end) of the token to analyse inside line `text`, given the caret span
    [a, b) (or the whole line)."""
    span = text[a:b]
    named = None
    if exc in ("NameError", "UnboundLocalError"):
        m = re.search(r"name '([^']+)'", msg) or re.search(r"variable '([^']+)'", msg)
        named = ("name", m.group(1)) if m else None
    elif exc == "ImportError":
        m = re.search(r"cannot import name '([^']+)'", msg)
        named = ("name", m.group(1)) if m else None
    elif exc == "ModuleNotFoundError":
        m = re.search(r"No module named '([^']+)'", msg)
        named = ("module", m.group(1).split(".")[0]) if m else None
    elif exc == "KeyError":
        key = msg.strip()
        named = ("key", key) if key and len(key) < 80 else None
    if named:
        kind, name = named
        pat = re.escape(name) if kind == "key" else rf"\b{re.escape(name)}\b"
        for base, hay in ((a, span), (0, text)):
            k = re.search(pat, hay)
            if k:
                return kind, base + k.start(), base + k.end()
    if exc == "AttributeError":
        m = re.search(r"has no attribute '([^']+)'", msg) or re.search(
            r"property '([^']+)' of", msg
        )
        name = m.group(1) if m else (msg.strip() if re.fullmatch(IDENT, msg.strip()) else None)
        if name:
            hits = [h.start() for h in re.finditer(rf"\.\s*{re.escape(name)}\b", span)]
            if hits:
                s = a + span.index(name, hits[-1])
                return "attr", s, s + len(name)
            k = text.find(name)
            if k >= 0:
                return "attr", k, k + len(name)
        m = list(re.finditer(rf"\.({IDENT})", span))
        if m:
            return "attr", a + m[-1].start(1), a + m[-1].end(1)
    # raised deeper: the generated call site that handed over the wrong object
    m = re.match(rf"\s*(?:{IDENT}\s*\.\s*)*({IDENT})\s*\(", span)
    if m and exc == "AttributeError":
        return "callsite", a + m.start(1), a + m.end(1)
    m = re.search(r"unexpected keyword argument '([^']+)'", msg)
    if m:
        k = re.search(rf"\b{re.escape(m.group(1))}\s*=", text)
        if k:
            return "kwarg", k.start(), k.start() + len(m.group(1))
    m = re.search(rf"((?:{IDENT}\.)*{IDENT})\(\) (?:missing|takes|got)", msg)
    names = []
    if m:  # Foo.__init__() -> Foo; obj.meth() -> meth
        parts = [x for x in m.group(1).split(".") if x != "<locals>"]
        names = [parts[-2] if parts[-1] == "__init__" and len(parts) > 1 else parts[-1]]
    for name in names:
        k = list(re.finditer(rf"\b{re.escape(name)}\s*\(", span)) or list(
            re.finditer(rf"\b{re.escape(name)}\s*\(", text)
        )
        if k:
            base = a if re.search(rf"\b{re.escape(name)}\s*\(", span) else 0
            s = base + k[0].start()
            return "call", s, s + len(name)
    m = re.match(rf"\s*(?:{IDENT}\s*\.\s*)*({IDENT})\s*\(", span)
    if m:
        return "call", a + m.start(1), a + m.end(1)
    # a wrong-typed operand (subscripting None, comparing None, ...): its first name
    for m in re.finditer(IDENT, span):
        if not keyword.iskeyword(m.group(0)):
            return "operand", a + m.start(), a + m.end()
    return "operand", a, b


# ------------------------------------------------------------------ completion mapping


def _locate_line(completion: str, line: str, nth: int) -> int | None:
    """Character offset in `completion` of the nth line whose stripped text equals line's."""
    body = line.strip()
    pos, seen = 0, 0
    for ln in completion.splitlines(keepends=True):
        if ln.strip() == body:
            if seen == nth:
                return pos + (len(ln) - len(ln.lstrip()))
            seen += 1
        pos += len(ln)
    return None


def map_to_completion(gen: dict, code: str, idx: int, s: int, e: int) -> dict | None:
    """Map columns [s, e) on line idx of the spliced code to a character span of the text
    the model generated (completion, or the per-method part that wrote that line)."""
    lines = code.splitlines()
    line = lines[idx]
    nth = sum(1 for ln in lines[:idx] if ln.strip() == line.strip())
    ind = len(line) - len(line.lstrip())
    texts = [(None, gen["completion"])]
    if gen.get("fim_per_method"):
        texts = [(k, p.get("completion", "")) for k, p in enumerate(gen.get("parts", []))]
        nth = 0  # a body line is matched within the part that wrote it
    for part, text in texts:
        start = _locate_line(text, line, nth)
        if start is not None:
            return {"part": part, "char_start": start + s - ind, "char_end": start + e - ind}
    return None


# ------------------------------------------------------------------ controls


def candidate_tokens(code: str) -> dict[str, list[tuple[int, int, int]]]:
    """(line index, start col, end col) of attribute names, call names and keyword names."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return {}
    out = defaultdict(list)
    lines = code.splitlines()
    for n in ast.walk(tree):
        if isinstance(n, ast.Attribute) and n.end_lineno == n.lineno:
            e = n.end_col_offset
            out["attr"].append((n.lineno - 1, e - len(n.attr), e))
            if isinstance(getattr(n, "_parent_call", None), ast.Call):
                pass
        elif isinstance(n, ast.Call):
            f = n.func
            name = f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", None)
            if name and f.end_lineno == f.lineno:
                out["call"].append((f.lineno - 1, f.end_col_offset - len(name), f.end_col_offset))
            for kw in n.keywords:
                if kw.arg:
                    ln = lines[kw.lineno - 1]
                    c = ln.find(kw.arg + "=", kw.col_offset)
                    if c >= 0:
                        out["kwarg"].append((kw.lineno - 1, c, c + len(kw.arg)))
    out["callsite"] = out["call"]
    out["operand"] = [
        (n.lineno - 1, n.col_offset, n.end_col_offset)
        for n in ast.walk(tree)
        if isinstance(n, ast.Name) and n.end_lineno == n.lineno
    ]
    out["name"] = out["operand"]
    out["module"] = [
        (n.lineno - 1, n.col_offset + len("import "), n.col_offset + len("import ") + len(a.name))
        for n in ast.walk(tree) if isinstance(n, ast.Import) and n.lineno == n.end_lineno
        for a in n.names[:1]
    ]  # fmt: skip
    out["key"] = [
        (c.lineno - 1, c.col_offset, c.end_col_offset)
        for n in ast.walk(tree) if isinstance(n, ast.Subscript)
        for c in [n.slice] if isinstance(c, ast.Constant) and c.lineno == c.end_lineno
    ]  # fmt: skip
    out["raise"] = [
        (x.lineno - 1, x.col_offset, x.end_col_offset)
        for n in ast.walk(tree) if isinstance(n, ast.Raise) and n.exc is not None
        for x in [n.exc.func if isinstance(n.exc, ast.Call) else n.exc]
        if x.lineno == x.end_lineno
    ]  # fmt: skip
    for text, i, s, e in code_tokens(code):  # syntax controls: the same token text
        out[f"tok:{text}"].append((i, s, e))
    return out


SKIP_TOK = {tokenize.COMMENT, tokenize.NL, tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT,
            tokenize.ENCODING, tokenize.ENDMARKER}  # fmt: skip
SYNTAX_TOKEN = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\"\"\"|'''|\S")


def code_tokens(code: str) -> list[tuple[str, int, int, int]]:
    """(text, line index, start col, end col) of the code's tokens, without comments and
    layout tokens; single-line tokens only. Empty if the code does not tokenize."""
    out = []
    try:
        for t in tokenize.generate_tokens(io.StringIO(code).readline):
            if t.type in SKIP_TOK or t.start[0] != t.end[0]:
                continue
            out.append((t.string, t.start[0] - 1, t.start[1], t.end[1]))
    except (tokenize.TokenError, IndentationError, SyntaxError):
        return []
    return out


def syntax_error_at(code: str) -> tuple[str, int, int, int] | None:
    """(message, line index, start col, end col) of the first error the compiler reports."""
    try:
        compile(code, "<generated>", "exec")
        return None
    except SyntaxError as err:
        lines = code.splitlines()
        if not err.lineno or err.lineno > len(lines):
            return None
        line = lines[err.lineno - 1]
        s = max((err.offset or 1) - 1, 0)
        if s >= len(line) or not line[s:].strip():  # points past the text: last token
            s = len(line.rstrip()) - 1
        s = max(s, len(line) - len(line.lstrip()))
        m = SYNTAX_TOKEN.match(line[s:])
        e = s + (m.end() if m else 1)
        return err.msg, err.lineno - 1, s, e


def first_divergence(code: str, reference: str) -> list[tuple[int, int, int]]:
    """Generated-token positions where `code` departs from `reference`, in order (callers
    take the first that lies in the model's own output)."""
    a, b = code_tokens(code), code_tokens(reference)
    if not a or not b:
        return []
    sm = difflib.SequenceMatcher(None, [t[0] for t in a], [t[0] for t in b], autojunk=False)
    return [
        a[i1][1:] for tag, i1, _i2, _j1, _j2 in sm.get_opcodes() if tag != "equal" and i1 < len(a)
    ]


def _is_prose(code: str) -> bool:
    """An answer whose first line is an English sentence rather than code."""
    first = next((ln.strip() for ln in code.splitlines() if ln.strip()), "")
    return bool(re.match(r"[A-Z][a-z]+ [a-z]+ [a-z]+", first)) and len(first.split()) >= 6


def _span_ok(gen: dict, m: dict, token_text: str) -> bool:
    completion = gen["completion"] if m["part"] is None else gen["parts"][m["part"]]["completion"]
    return completion[m["char_start"] : m["char_end"]] == token_text


def in_prompt(token_text: str, prompt: str) -> bool:
    """Whether the identifier in token_text appears as a whole word in the prompt."""
    name = token_text.strip().lstrip(".")
    return bool(name) and re.search(r"\b" + re.escape(name) + r"\b", prompt) is not None


def _all_prompts(gen: dict) -> str:
    """The prompt text of a generation (all per-method prompts for FIM classes)."""
    parts = gen.get("parts") or []
    return "\n".join([gen.get("prompt", "")] + [q.get("prompt", "") for q in parts])


def pick_control(case: dict, pool: list[dict], rng: random.Random,
                 case_prompt: str | None = None) -> dict | None:  # fmt: skip
    """A token of the same kind from a passing generation of the same model, preferring
    the same granularity, the same in-prompt status (whether the name appears in the
    prompt; added 2026-11-12, because names in the prompt are copied by attention and the
    others recalled by MLPs) and the nearest relative line position."""
    cands = [p for p in pool if p["model"] == case["model"] and p["target_id"] != case["target_id"]]
    same = [p for p in cands if p["granularity"] == case["granularity"]] or cands
    key = case.get("control_key", case["kind"])
    toks = [(p, t) for p in same for t in p["tokens"].get(key, [])]
    if not toks:
        return None
    matched = None
    if case_prompt is not None and case.get("token_text"):
        want = in_prompt(case["token_text"], case_prompt)
        alike = [(p, t) for p, t in toks
                 if in_prompt(p["code"].splitlines()[t[0]][t[1]:t[2]], _all_prompts(p["gen"])) == want]  # fmt: skip
        matched = bool(alike)
        toks = alike or toks
    rel = case["line_index"] / max(case["n_lines"], 1)
    toks.sort(key=lambda pt: abs(pt[1][0] / max(pt[0]["n_lines"], 1) - rel))
    p, (idx, s, e) = rng.choice(toks[:20])
    m = map_to_completion(p["gen"], p["code"], idx, s, e)
    if m is None:
        return None
    return {"model": p["model"], "target_id": p["target_id"], "gen_key": p["gen"]["gen_key"],
            "kind": case["kind"], "token_text": p["code"].splitlines()[idx][s:e],
            "line_index": idx, "in_prompt_matched": matched, **m}  # fmt: skip


# ------------------------------------------------------------------ main


def load_gens(gens: Path) -> dict[str, dict]:
    """Generation records by gen_key, from run shards (<model>/*.jsonl) or the committed
    pilot files (*.jsonl.gz)."""
    out = {}
    shards = (
        sorted(gens.glob("*/*.jsonl"))
        + sorted(gens.glob("*.jsonl"))
        + sorted(gens.glob("*.jsonl.gz"))
    )
    for shard in shards:
        opener = gzip.open if shard.suffix == ".gz" else open
        for ln in opener(shard, "rt"):
            try:
                g = json.loads(ln)
            except json.JSONDecodeError:
                continue
            if "gen_key" in g:  # skipped_too_long.jsonl rows carry none
                out[g["gen_key"]] = g
    return out


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m rg5.rq1.locate")
    p.add_argument("--evals", type=Path, required=True)
    p.add_argument("--targets", type=Path, required=True)
    p.add_argument("--gens", type=Path, required=True)
    p.add_argument("--excluded", type=Path)
    p.add_argument("--out", type=Path, default=Path("runs/rq1"))
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)
    rng = random.Random(args.seed)

    targets = {json.loads(ln)["target_id"]: json.loads(ln) for ln in args.targets.open()}
    excluded = set()
    if args.excluded and args.excluded.exists():
        excluded = {ln.split(",")[0] for ln in args.excluded.read_text().splitlines()[1:]}
    gens = load_gens(args.gens)
    evals = [json.loads(ln) for ln in args.evals.open() if ln.strip()]
    evals = [e for e in evals if e["target_id"] not in excluded and e["gen_key"] in gens]

    from rg5 import models
    from rg5.evaluate import candidate_code, code_from_output

    def first_mapped(gen, code, positions):
        lines = code.splitlines()
        for idx, s, e in positions:
            tok = lines[idx][s:e]
            if tok[:1] in "\"'" and lines[idx].strip() == tok:
                continue  # a docstring the model reworded is not a decision about the code
            m = map_to_completion(gen, code, idx, s, e)
            if m is not None and _span_ok(gen, m, code.splitlines()[idx][s:e]):
                return idx, s, e, m
        return None

    pool = []
    for ev in evals:
        if ev["outcome"] == "pass" and ev.get("generated"):
            code, g = textwrap.dedent(ev["generated"]), gens[ev["gen_key"]]
            toks = candidate_tokens(code)
            ref = textwrap.dedent(targets[ev["target_id"]]["ground_truth"])
            d = first_mapped(g, code, first_divergence(code, ref))
            toks["divergence"] = [d[:3]] if d else []
            pool.append({"model": ev["model"], "target_id": ev["target_id"],
                         "granularity": ev["granularity"], "gen": g, "code": code,
                         "n_lines": len(code.splitlines()), "tokens": toks})  # fmt: skip

    cases, skipped = [], defaultdict(int)
    for ev in evals:
        t, g = targets[ev["target_id"]], gens[ev["gen_key"]]
        exc, msg = ev.get("exception"), ev.get("message") or ""
        extra: dict = {}
        if ev["outcome"] == "syntax_error":
            if ev.get("finish_reason") == "length":
                skipped["syntax_truncated"] += 1
                continue
            instruct = models.get(ev["model"]).instruct
            code, _why = candidate_code(t, g, instruct, g.get("prompt_format") == "fim")
            if code is None:
                code = code_from_output(g["completion"])
            code = textwrap.dedent(code)
            if _is_prose(code):
                skipped["prose_answer"] += 1  # explained the code instead of writing it
                continue
            loc = syntax_error_at(code)
            if loc is None:
                skipped["syntax_only_in_file"] += 1  # compiles alone, fails in the file
                continue
            msg, idx, s, e = loc
            exc, kind, track, raised, carets = "SyntaxError", "syntax", "token", True, True
            text = code.splitlines()[idx]
            extra["control_key"] = f"tok:{text[s:e]}"
        elif ev["outcome"] == "test_fail":
            code = textwrap.dedent(ev.get("generated") or "")
            n = len(code.splitlines())
            fr = frames(ev.get("traceback") or "")
            in_gen = [f for f in fr if f["file"].endswith(t["file"]) and t["start_line"] <= f["line"] < t["start_line"] + n]  # fmt: skip
            if in_gen and exc not in DIVERGENCE:
                f = in_gen[-1]
                idx = f["line"] - t["start_line"]
                text = code.splitlines()[idx]
                cols = (
                    _gen_col(*f["span"], ev["generated"].splitlines()[idx]) if f["span"] else None
                )
                if cols:  # columns are relative to the spliced (indented) line
                    dd = len(ev["generated"].splitlines()[idx]) - len(text)
                    cols = (max(cols[0] - dd, 0), max(cols[1] - dd, 0))
                a, b = cols or (len(text) - len(text.lstrip()), len(text))
                kind, s, e = focus(exc or "", msg, text, a, b)
                kw = re.search(r"unexpected keyword argument '([^']+)'", msg)
                if kind != "kwarg" and kw:  # multi-line call: the keyword sits on a later line
                    for j in range(idx, min(idx + 20, n)):
                        k = re.search(rf"\b{re.escape(kw.group(1))}\s*=", code.splitlines()[j])
                        if k:
                            idx, text = j, code.splitlines()[j]
                            kind, s, e = "kwarg", k.start(), k.start() + len(kw.group(1))
                            break
                track, raised, carets = "token", f is fr[-1], bool(cols)
                if text.lstrip().startswith("raise "):
                    kind = "raise"  # the model's own raise: the decision is the condition
                    extra["control_key"] = "raise"
            else:  # no generated token to blame: first divergence from the original
                ref = textwrap.dedent(t["ground_truth"])
                d = first_mapped(g, code, first_divergence(code, ref))
                if d is None:
                    skipped["no_divergence"] += 1
                    continue
                idx, s, e, _m = d
                text = code.splitlines()[idx]
                kind, track, raised, carets = "divergence", "divergence", False, False
                extra["outside_generated"] = exc not in DIVERGENCE
        else:
            skipped[ev["outcome"]] += 1
            continue
        m = map_to_completion(g, code, idx, s, e)
        if m is None:
            skipped["not_in_completion"] += 1  # e.g. the line is the given signature
            continue
        if not _span_ok(g, m, text[s:e]):
            skipped["span_mismatch"] += 1
            continue
        case = {"model": ev["model"], "target_id": ev["target_id"], "gen_key": ev["gen_key"],
                "repo": ev["repo"], "granularity": ev["granularity"], "track": track,
                "error_class": "behaviour" if track == "divergence" else error_class(exc),
                "exception": exc, "message": msg[:200], "kind": kind,
                "raised_in_generated": raised, "has_carets": carets,
                "token_text": text[s:e], "line_text": text.strip(), "line_index": idx,
                "n_lines": len(code.splitlines()), **extra, **m}  # fmt: skip
        prompt = (
            g.get("prompt", "") if m["part"] is None else g["parts"][m["part"]].get("prompt", "")
        )
        case["control"] = pick_control(case, pool, rng, prompt)
        cases.append(case)

    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "cases.jsonl").open("w") as fh:
        for c in cases:
            fh.write(json.dumps(c) + "\n")
    by = defaultdict(int)
    for c in cases:
        by[(c["track"], c["error_class"])] += 1
    print(f"{len(cases)} cases located: {dict(by)}; skipped {dict(skipped)}")


if __name__ == "__main__":
    main()
