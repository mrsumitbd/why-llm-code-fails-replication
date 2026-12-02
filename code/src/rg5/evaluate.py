"""Splice generated code into its repo and run the tests that cover the target.

    python -m rg5.evaluate --targets targets.jsonl --gens runs/generations --pilot data/pilot \
        --out runs/evaluations --jobs 4

Per generation: extract the target from the model output, re-indent it, replace the
original lines, byte-compile the file, run the covering tests with JUnit output, restore the
file, and classify the outcome. Evaluations are keyed by gen_key, so reruns skip finished
ones (the same ledger idea as generation). Generations of the same repo run one at a time
because editable installs import from the checkout itself.

Outcomes: pass | test_fail | syntax_error | no_target (no def/class with the target's
name in the output) | timeout. For failures we keep the exception type, message and full
traceback, and whether the failing frame lies inside the generated lines (error raised in
generated code, the RQ1 notion of an error token's location).
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import re
import subprocess
import tempfile
import textwrap
import threading
import time
import xml.etree.ElementTree as ET
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from rg5.exec.apptainer import repo_dirname
from rg5.prompts import target_head

# The closing fence must start a line: a ``` inside a string literal must not end the block.
FENCE = re.compile(r"```(?:python|py|Python)?[ \t]*\n(.*?)(?:\n[ \t]*```|\Z)", re.DOTALL)


# ---------------------------------------------------------------- extraction / splice


def code_from_output(text: str) -> str:
    blocks = FENCE.findall(text)
    if blocks:
        return max(blocks, key=len)  # the code answer is the longest block
    return text


def base_continuation(skeleton: str, completion: str, indent: str) -> str:
    """Base model: skeleton + continuation, cut where the code returns to the target's
    indentation level or shallower (the next definition)."""
    out = []
    for line in completion.splitlines():
        stripped = line.strip()
        dedented = not line.startswith((indent + " ", indent + "\t"))
        if stripped and dedented and not stripped.startswith(("#", ")", "]", "}")):
            break
        out.append(line)
    return skeleton + "\n".join(out).rstrip() + "\n"


def find_node(code: str, qualname: str, kind: str) -> str | None:
    """Return the source (with decorators) of the def/class named like the target."""
    name = qualname.split(".")[-1]
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    lines = code.splitlines()
    want = ast.ClassDef if kind == "class" else (ast.FunctionDef, ast.AsyncFunctionDef)
    for node in ast.walk(tree):
        if isinstance(node, want) and node.name == name:
            start = min([node.lineno] + [d.lineno for d in node.decorator_list])
            return textwrap.dedent("\n".join(lines[start - 1 : node.end_lineno])) + "\n"
    return None


def candidate_code(
    target: dict, gen: dict, instruct: bool, fim: bool = False
) -> tuple[str | None, str]:
    """(code to splice or None, reason)."""
    if gen.get("fim_per_method"):  # already assembled from per-method FIM bodies
        node = find_node(textwrap.dedent(gen["completion"]), target["qualname"], target["kind"])
        return (
            (node, "ok")
            if node is not None
            else (textwrap.dedent(gen["completion"]), "syntax_error")
        )
    if instruct:
        code = code_from_output(gen["completion"])
        node = find_node(textwrap.dedent(code), target["qualname"], target["kind"])
        if node is not None:
            return node, "ok"
        if target["kind"] != "class" and not _defines_something(code):
            # Instruct models often answer a skeleton with the body only; put it back under
            # the given signature/docstring.
            for body in (code, first_block(code)):
                node = find_node(body_under_skeleton(target["skeleton"], body),
                                 target["qualname"], target["kind"])  # fmt: skip
                if node is not None:
                    return node, "ok_body_only"
        try:
            ast.parse(textwrap.dedent(code))
            return None, "no_target"
        except SyntaxError:
            return None, "syntax_error"
    head = target_head(target) if fim else target["skeleton"]
    full = base_continuation(head, gen["completion"], target["indent"])
    node = find_node(textwrap.dedent(full), target["qualname"], target["kind"])
    if node is None:
        return textwrap.dedent(full), "syntax_error"
    return node, "ok"


def _runs_to_end(completion: str, indent: str) -> bool:
    """True if every non-blank line stays inside a block at `indent` (no dedent back out)."""
    for line in completion.splitlines():
        s = line.strip()
        if (
            s
            and not line.startswith((indent + " ", indent + "\t"))
            and not s.startswith(("#", ")", "]", "}"))
        ):
            return False
    return True


def repetition_share(token_ids: list[int], tail: int = 400, n: int = 8) -> float:
    """Share of repeated n-grams in the last `tail` tokens (0 = none, near 1 = a loop)."""
    t = token_ids[-tail:]
    grams = [tuple(t[i : i + n]) for i in range(len(t) - n + 1)]
    return 1 - len(set(grams)) / len(grams) if grams else 0.0


LOOP_SHARE = 0.5  # at least half of the tail's 8-grams repeat: greedy decoding is looping


def repetition_loop(gen: dict) -> bool:
    """Did the generation hit the token limit while stuck repeating itself?"""
    parts = gen.get("parts") if gen.get("fim_per_method") else [gen]
    return any(
        p.get("finish_reason") == "length"
        and repetition_share(p.get("token_ids", [])) >= LOOP_SHARE
        for p in parts or []
    )


def target_truncated(target: dict, gen: dict, instruct: bool) -> bool:
    """Was the target itself cut off by the token limit? Hitting the limit after the target
    is complete (an instruct model still explaining, a base model writing the next function)
    does not count."""
    if gen.get("fim_per_method"):
        from rg5.fim_class import class_items

        items = class_items(target)
        return any(
            p.get("finish_reason") == "length" and _runs_to_end(p.get("completion", ""),
                                                               items[p["item"]].indent)
            for p in gen.get("parts", [])
        )  # fmt: skip
    if gen.get("finish_reason") != "length":
        return False
    text = gen["completion"]
    if instruct:
        i = text.find("```")
        return i < 0 or not re.search(r"\n[ \t]*```", text[i + 3 :])
    return _runs_to_end(text, target["indent"])


def _defines_something(code: str) -> bool:
    try:
        tree = ast.parse(textwrap.dedent(code))
    except SyntaxError:
        return False
    return any(
        isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) for n in tree.body
    )


def first_block(code: str) -> str:
    """Lines up to the first non-blank line indented less than the first one: a body-only
    answer that runs on into the next methods of the class is cut where the body ends."""
    lines = code.strip("\n").splitlines()
    if not lines:
        return code
    ind = len(lines[0]) - len(lines[0].lstrip())
    out = []
    for ln in lines:
        if ln.strip() and len(ln) - len(ln.lstrip()) < ind:
            break
        out.append(ln)
    return "\n".join(out) + "\n"


def body_under_skeleton(skeleton: str, body: str) -> str:
    sk = textwrap.dedent(skeleton)
    def_line = next(ln for ln in sk.splitlines() if ln.lstrip().startswith(("def ", "async def ")))
    indent = def_line[: len(def_line) - len(def_line.lstrip())] + "    "
    return (
        sk.rstrip("\n") + "\n" + textwrap.indent(textwrap.dedent(body).strip("\n"), indent) + "\n"
    )


def splice(original: str, target: dict, code: str) -> str:
    """Replace the target's lines, keeping the file's own line endings (some repos use CRLF)."""
    nl = "\r\n" if "\r\n" in original else "\n"
    lines = original.splitlines()
    new = textwrap.indent(code.rstrip("\n"), target["indent"]).splitlines()
    out = lines[: target["start_line"] - 1] + new + lines[target["end_line"] :]
    return nl.join(out) + (nl if original.endswith(("\n", "\r")) else "")


# ---------------------------------------------------------------- running tests


def parse_junit(path: Path) -> list[dict]:
    if not path.exists():
        return []
    fails = []
    for case in ET.parse(path).getroot().iter("testcase"):
        for tag in ("failure", "error"):
            el = case.find(tag)
            if el is not None:
                fails.append(
                    {
                        "test": f"{case.get('classname')}::{case.get('name')}",
                        "kind": tag,
                        "message": (el.get("message") or "")[:500],
                        "traceback": (el.text or "")[-6000:],
                    }
                )
    return fails


EXC_NAME = re.compile(
    r"^(?:E\s+)?((?:[A-Za-z_]\w*\.)*[A-Za-z_]\w*(?:Error|Exception|Exit|Interrupt|Warning|Failure|Failed|Timeout))\b:?\s?(.*)$",
    re.MULTILINE,
)


def exception_of(tb: str, message: str) -> tuple[str, str]:
    """Exception class of a pytest failure: from JUnit's message first, then the last
    `E   SomethingError: ...` line of the traceback; bare `assert` lines are AssertionError."""
    msg = (message or "").strip()
    m = EXC_NAME.match(msg)
    if m:
        return m.group(1).split(".")[-1], m.group(2)[:300]
    if msg.startswith("assert"):
        return "AssertionError", msg[:300]
    last = None
    for last in EXC_NAME.finditer(tb or ""):
        pass
    if last:
        return last.group(1).split(".")[-1], last.group(2)[:300]
    if re.search(r"^E\s+assert", tb or "", re.MULTILINE):
        return "AssertionError", msg[:300]
    return "Other", msg[:300]


def in_generated(tb: str, file: str, start: int, n_new: int) -> bool:
    """True if a traceback frame points into the generated lines of the spliced file."""
    for m in re.finditer(r"^(\S+\.py):(\d+): ", tb, re.MULTILINE):
        if m.group(1).endswith(file) and start <= int(m.group(2)) < start + n_new:
            return True
    return False


def raised_in_generated(tb: str, file: str, start: int, n_new: int) -> bool:
    """True if the raising (last) traceback frame is a generated line. in_generated only
    says generated code is on the stack; the error may be raised deeper, e.g. in a helper
    the generated code passed a wrong-typed argument to."""
    frames = list(re.finditer(r"^(\S+\.py):(\d+): ", tb, re.MULTILINE))
    if not frames:
        return False
    m = frames[-1]
    return m.group(1).endswith(file) and start <= int(m.group(2)) < start + n_new


def run_tests(
    src: Path, venv: Path | None, tests: list[str], timeout: int, container=None
) -> tuple[int | None, list[dict], str]:
    """Run `tests` with pytest. `container` (rg5.data.envs.Container) runs them offline in
    the repo's Apptainer image instead of a local venv."""
    with tempfile.TemporaryDirectory(dir=container.tmp_dir() if container else None) as tmp:
        junit = Path(tmp) / "junit.xml"
        env = {k: v for k, v in os.environ.items() if not k.lower().endswith("_proxy")}
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        rootdir = container.inner_src if container else src  # the path pytest sees
        args = ["--tb=long", f"--rootdir={rootdir}", f"--junitxml={junit}", *tests]
        if container:
            # pytest-cov is always installed there (envs.TOOLS); a repo's own addopts such as
            # --cov-fail-under=95 would fail a run of a few tests that all pass
            cmd = container.pytest(["--no-cov", *args])
        else:
            cmd = [str(venv / "bin/python"), "-m", "pytest", "-q", "-p", "no:cacheprovider",
                   *args]  # fmt: skip
        try:
            # own session: generated code that signals its process group (os.killpg) must
            # end its own test run, not the evaluator that launched it
            p = subprocess.run(cmd, cwd=src, env=env, capture_output=True, text=True,
                               timeout=timeout, check=False, start_new_session=True)  # fmt: skip
            return p.returncode, parse_junit(junit), (p.stdout + p.stderr)[-3000:]
        except subprocess.TimeoutExpired:
            return None, parse_junit(junit), "TIMEOUT"


def evaluate_one(
    target: dict,
    gen: dict,
    pilot: Path,
    instruct: bool,
    timeout: int,
    fim: bool = False,
    container=None,
) -> dict:
    """`pilot` is the root holding src/<name> (and envs/<name>/venv for local runs); with
    `container` the tests run in the main-study Apptainer environment instead."""
    name = repo_dirname(target["repo"])
    src = container.src if container else (pilot / "src" / name).resolve()
    venv = None if container else (pilot / "envs" / name / "venv").resolve()
    rec = {"gen_key": gen["gen_key"], "target_id": target["target_id"], "model": gen["model"],
           "repo": target["repo"], "granularity": target["granularity"], "kind": target["kind"],
           "n_deps": target["n_deps"], "has_docstring": target["has_docstring"],
           "finish_reason": gen.get("finish_reason"), "prompt_format": gen.get("prompt_format"),
           "n_tests": len(target["covering_tests"]),
           "truncated": target_truncated(target, gen, instruct),
           "repetition_loop": repetition_loop(gen)}  # fmt: skip
    code, why = candidate_code(target, gen, instruct, fim)
    if code is None:
        return {**rec, "outcome": why}
    path = src / target["file"]
    raw = path.read_bytes()  # restored byte-for-byte afterwards
    original = raw.decode("utf-8", errors="surrogateescape")
    patched = splice(original, target, code)
    try:
        compile(patched, str(path), "exec")
    except SyntaxError as e:
        return {
            **rec,
            "outcome": "syntax_error",
            "exception": "SyntaxError",
            "message": str(e)[:300],
        }
    n_new = len(code.rstrip("\n").splitlines())
    t0 = time.monotonic()
    try:
        path.write_bytes(patched.encode("utf-8", errors="surrogateescape"))
        rc, fails, tail = run_tests(src, venv, target["covering_tests"], timeout, container)
    finally:
        path.write_bytes(raw)
    rec["test_seconds"] = round(time.monotonic() - t0, 1)
    rec["generated"] = code
    if rc is None:
        return {**rec, "outcome": "timeout"}
    if rc == 0:
        return {**rec, "outcome": "pass"}
    first = fails[0] if fails else {"traceback": tail, "message": tail[-300:], "test": None}
    exc, msg = exception_of(first["traceback"], first["message"])
    return {
        **rec,
        "outcome": "test_fail",
        "pytest_exit": rc,
        "n_failed": len(fails),
        "failed_test": first["test"],
        "exception": exc,
        "message": msg,
        "in_generated_code": in_generated(
            first["traceback"], target["file"], target["start_line"], n_new
        ),
        "raised_in_generated": raised_in_generated(
            first["traceback"], target["file"], target["start_line"], n_new
        ),
        "traceback": first["traceback"],
    }


def main(argv: list[str] | None = None) -> None:
    from rg5 import models

    p = argparse.ArgumentParser(prog="python -m rg5.evaluate")
    p.add_argument("--targets", type=Path, required=True)
    p.add_argument("--gens", type=Path, required=True, help="dir with <model>/*.jsonl shards")
    p.add_argument("--pilot", type=Path, default=Path("data/pilot"))
    p.add_argument("--out", type=Path, default=Path("runs/evaluations"))
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--timeout", type=int, default=300)
    args = p.parse_args(argv)

    targets = {json.loads(ln)["target_id"]: json.loads(ln) for ln in args.targets.open()}
    args.out.mkdir(parents=True, exist_ok=True)
    out_file = args.out / "evaluations.jsonl"
    done = set()
    if out_file.exists():
        done = {json.loads(ln)["gen_key"] for ln in out_file.open() if ln.strip()}
    by_repo: dict[str, list[tuple[dict, dict]]] = defaultdict(list)
    for shard in sorted(args.gens.glob("*/*.jsonl")):
        for ln in shard.open():
            try:
                g = json.loads(ln)
            except json.JSONDecodeError:
                continue
            if g["gen_key"] not in done and g["target_id"] in targets:
                done.add(g["gen_key"])
                by_repo[targets[g["target_id"]]["repo"]].append((targets[g["target_id"]], g))
    total = sum(map(len, by_repo.values()))
    print(f"{total} generations to evaluate across {len(by_repo)} repos", flush=True)
    lock = threading.Lock()

    def work(items):
        for t, g in items:
            spec = models.get(g["model"])
            fim = g.get("prompt_format") == "fim"
            r = evaluate_one(t, g, args.pilot, spec.instruct, args.timeout, fim)
            with lock, out_file.open("a") as f:
                f.write(json.dumps(r) + "\n")

    with ThreadPoolExecutor(args.jobs) as ex:
        list(ex.map(work, by_repo.values()))


if __name__ == "__main__":
    main()
