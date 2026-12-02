"""Skeleton-completion prompts (proposal: skeleton completion, greedy decoding, fixed seed).

The model sees optional repository context plus the target's signature and docstring,
and writes the body. Instruct models get the chat template with the code fenced; the
base model (StarCoder2) gets a fill-in-the-middle prompt: the file before the target plus
the target's head (signature + docstring) as prefix, the file after the target as suffix,
and it writes the body as the middle.
"""

from __future__ import annotations

import ast
import textwrap

from rg5.models import ModelSpec

# StarCoder2's FIM sentinels (PSM order: prefix, suffix, middle)
FIM_PREFIX, FIM_SUFFIX, FIM_MIDDLE = "<fim_prefix>", "<fim_suffix>", "<fim_middle>"

SYSTEM = (
    "You are completing a Python function or class from a real repository. "
    "Reply with the complete code of the target only, in one ```python block."
)


def user_message(skeleton: str, context: str = "") -> str:
    parts = []
    if context:
        parts.append(f"Repository context:\n```python\n{context.rstrip()}\n```")
    parts.append(f"Complete this code:\n```python\n{skeleton.rstrip()}\n```")
    return "\n\n".join(parts)


def build_prompt(spec: ModelSpec, tokenizer, skeleton: str, context: str = "") -> str:
    """Return the exact prompt string fed to the tokenizer (kept for replay/provenance)."""
    if not spec.instruct:
        prefix = f"{context.rstrip()}\n\n\n" if context else ""
        return prefix + skeleton.rstrip() + "\n"
    messages = [{"role": "user", "content": user_message(skeleton, context)}]
    # CodeLlama's and DeepSeek's templates fold a system turn in differently; prepending
    # the instruction to the user turn behaves the same across all four instruct models.
    messages[0]["content"] = SYSTEM + "\n\n" + messages[0]["content"]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def _window(lines: list[str], center: int, max_chars: int) -> list[str]:
    """Keep whole lines around `center` until the character budget is spent."""
    lo = hi = center
    used = len(lines[center])
    while used < max_chars and (lo > 0 or hi < len(lines) - 1):
        if lo > 0:
            lo -= 1
            used += len(lines[lo]) + 1
        if hi < len(lines) - 1 and used < max_chars:
            hi += 1
            used += len(lines[hi]) + 1
    return lines[lo : hi + 1]


def target_head(target: dict) -> str:
    """What precedes the body the model writes: the skeleton for functions/methods, and the
    class header + docstring for classes (a class skeleton's `...` stubs cannot be filled
    by one middle, so with FIM the base model writes the whole class body)."""
    if target["kind"] != "class":
        return target["skeleton"]
    gt = target["ground_truth"]
    tree = ast.parse(textwrap.dedent(gt))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef))
    first = cls.body[0]
    is_doc = isinstance(first, ast.Expr) and isinstance(getattr(first, "value", None), ast.Constant) \
        and isinstance(first.value.value, str)  # fmt: skip
    end = first.end_lineno if is_doc else first.lineno - 1
    return "\n".join(gt.splitlines()[:end]) + "\n"


def fim_prompt(target: dict, context_chars: int = 20_000) -> str:
    """Fill-in-the-middle prompt for the "none" condition: up to 3/4 of the character budget
    for the file before the target, the rest for the file after it."""
    lines = target["context"].splitlines()
    marker = next(i for i, ln in enumerate(lines) if ln.lstrip().startswith("# <<< "))
    keep, used = [], 0
    for ln in reversed(lines[:marker]):
        used += len(ln) + 1
        if used > context_chars * 3 // 4:
            break
        keep.append(ln)
    before = "\n".join(reversed(keep))
    after, used = [], 0
    for ln in lines[marker + 1 :]:
        used += len(ln) + 1
        if used > context_chars // 4:
            break
        after.append(ln)
    prefix = (before + "\n" if before else "") + target_head(target)
    suffix = "\n" + "\n".join(after) + ("\n" if after else "")
    return f"{FIM_PREFIX}{prefix}{FIM_SUFFIX}{suffix}{FIM_MIDDLE}"


def target_prompt(spec: ModelSpec, tokenizer, target: dict, context_chars: int = 20_000) -> str:
    """Prompt for one extracted target (see rg5.data.targets), "none" context condition:
    the in-file context only, with the target cut out and marked.

    Instruct models see the marked file plus the skeleton. The base model sees the file
    up to the target followed by the skeleton, and continues the body (left-to-right),
    unless it is a FIM model, which also sees the file after the target (fim_prompt).
    """
    if spec.fim:
        return fim_prompt(target, context_chars)
    lines = target["context"].splitlines()
    marker = next(i for i, ln in enumerate(lines) if ln.lstrip().startswith("# <<< "))
    if not spec.instruct:
        prefix = lines[:marker]
        keep, used = [], 0
        for ln in reversed(prefix):
            used += len(ln) + 1
            if used > context_chars:
                break
            keep.append(ln)
        text = "\n".join(reversed(keep))
        return (text + "\n" if text else "") + target["skeleton"]
    ctx = "\n".join(_window(lines, marker, context_chars))
    return build_prompt(spec, tokenizer, target["skeleton"], ctx)
