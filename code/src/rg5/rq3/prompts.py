"""RQ3 condition prompts: the "none" prompt with the context segments inserted.

The context goes in one place for every prompt format, so that the "none" part of the
prompt is byte-identical across conditions (needed by the same-token test):

- chat prompts (instruction-tuned models): right after "Repository context:\\n```python\\n",
  i.e. in front of the file window, inside the same code block;
- fill-in-the-middle prompts (StarCoder2, including each per-method class prompt): right
  after <fim_prefix>, i.e. in front of the code before the target.

Conditions are named by their segments: none, rag, cag, kag, cag+rag, kag+rag, kag+cag,
kag+cag+rag, and the controls oracle and noise1/noise2/noise3 (noise of the length of one,
two or three segments, from another repository). `rev:` in front of a name reverses the
segment order (position check).
"""

from __future__ import annotations

from rg5.prompts import FIM_PREFIX
from rg5.rq3.context import HEADERS, SEGMENTS, assemble

CHAT_ANCHOR = "Repository context:\n```python\n"
COMBOS = ("rag", "cag", "kag", "cag+rag", "kag+rag", "kag+cag", "kag+cag+rag")
CONTROLS = ("oracle", "noise1", "noise2", "noise3")
CONDITIONS = ("none", *COMBOS, *CONTROLS)


def parts_of(cond: str) -> tuple[list[str], tuple[str, ...]]:
    """Segments and order for a condition name."""
    rev = cond.startswith("rev:")
    name = cond[4:] if rev else cond
    if name == "none":
        return [], SEGMENTS
    parts = name.split("+")
    order = tuple(reversed(SEGMENTS)) if rev else SEGMENTS
    return parts, order


def noise_text(segments: dict, k: int, lengths: dict | None = None) -> str:
    """Noise as long as k segments: the mean assembled length of the conditions with k
    segments for this target (so noise_k matches them in amount)."""
    if lengths is None:
        lengths = {c: len(assemble(segments, c.split("+"))[0]) for c in COMBOS}
    ks = [v for c, v in lengths.items() if c.count("+") + 1 == k and v > 0]
    n = int(sum(ks) / len(ks)) if ks else 0
    body = segments.get("noise", "")
    hdr = len(HEADERS["noise"]) + 4
    out, used = [], 0
    for ln in body.splitlines():
        if used + len(ln) + 1 > max(n - hdr, 0):
            break
        out.append(ln)
        used += len(ln) + 1
    return "\n".join(out)


def context_for(segments: dict, cond: str) -> tuple[str, dict]:
    """Assembled context text and segment spans (relative to the text) for a condition."""
    if cond.startswith("noise"):
        k = int(cond[-1])
        return assemble({"noise": noise_text(segments, k)}, ["noise"])
    parts, order = parts_of(cond)
    if not parts:
        return "", {}
    return assemble(segments, parts, order)


def anchor(prompt: str) -> int:
    """Character offset where context is inserted in a generation prompt."""
    i = prompt.find(CHAT_ANCHOR)
    if i >= 0:
        return i + len(CHAT_ANCHOR)
    i = prompt.find(FIM_PREFIX)
    if i >= 0:
        return i + len(FIM_PREFIX)
    raise ValueError("no context anchor in prompt")


def scaled(segments: dict, scale: float) -> dict:
    """Every segment cut to `scale` of its length (whole lines), for prompts that would
    not fit the model's context otherwise."""
    if scale >= 1.0:
        return segments
    from rg5.rq3.context import _cut

    return {k: _cut(v, int(len(v) * scale)) for k, v in segments.items()}


def with_context(prompt: str, segments: dict, cond: str, scale: float = 1.0) -> tuple[str, dict]:
    """The prompt for a condition and each segment's absolute char span in it (plus
    'context', the whole inserted block)."""
    text, spans = context_for(scaled(segments, scale), cond)
    if not text:
        return prompt, {}
    at = anchor(prompt)
    out = prompt[:at] + text + prompt[at:]
    abs_spans = {k: (a + at, b + at) for k, (a, b) in spans.items()}
    abs_spans["context"] = (at, at + len(text))
    return out, abs_spans
