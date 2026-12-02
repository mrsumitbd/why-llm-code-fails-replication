from rg5 import models
from rg5.prompts import build_prompt


class FakeTokenizer:
    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        assert not tokenize and add_generation_prompt
        return "<user>" + messages[0]["content"] + "<assistant>"


SKELETON = 'def f(x):\n    """Double x."""\n'


def test_base_model_gets_raw_prefix():
    p = build_prompt(models.get("starcoder2-7b"), FakeTokenizer(), SKELETON, context="import os")
    assert p == "import os\n\n\n" + SKELETON


def test_instruct_model_gets_chat_template():
    p = build_prompt(models.get("qwen25-coder-7b"), FakeTokenizer(), SKELETON, context="import os")
    assert p.startswith("<user>You are completing")
    assert "Repository context:\n```python\nimport os\n```" in p
    assert p.endswith("```<assistant>")


def test_fim_prompt_and_head():
    from rg5.evaluate import candidate_code
    from rg5.prompts import FIM_MIDDLE, FIM_PREFIX, FIM_SUFFIX, fim_prompt, target_head

    gt = 'class A:\n    """Doc."""\n\n    def f(self):\n        return 1\n'
    t = {
        "kind": "class", "qualname": "A", "indent": "", "ground_truth": gt,
        "skeleton": 'class A:\n    """Doc."""\n\n    def f(self):\n        ...\n',
        "context": "import os\n# <<< class `A` goes here >>>\nB = A()\n",
    }  # fmt: skip
    assert target_head(t) == 'class A:\n    """Doc."""\n'
    p = fim_prompt(t)
    assert p.startswith(FIM_PREFIX + "import os\nclass A:") and p.endswith(FIM_MIDDLE)
    assert "B = A()" in p.split(FIM_SUFFIX)[1]
    code, why = candidate_code(
        t, {"completion": "\n    def f(self):\n        return 1\nB = 2\n"}, False, True
    )
    assert why == "ok" and "return 1" in code and "B = 2" not in code


def test_fim_per_method_classes(tmp_path):
    import ast
    import json
    import types

    from rg5 import fim_class, generate

    gt = (
        "class A:\n"
        '    """Doc."""\n'
        "    X = 1\n\n"
        "    def f(self):\n"
        "        return self.X\n\n"
        "    @property\n"
        "    def g(self):\n"
        '        """G."""\n'
        "        return 2\n"
    )
    t = {
        "target_id": "t1", "repo": "o/r", "kind": "class", "qualname": "A", "indent": "",
        "ground_truth": gt, "skeleton": "", "context": "import os\n# <<< class `A` goes here >>>\n",
    }  # fmt: skip
    items = fim_class.class_items(t)
    assert [i.kind for i in items] == ["keep", "method", "method"]
    p = fim_class.method_prompt(t, {1: "        return self.X\n"}, 2)
    assert "return self.X" in p.split("<fim_suffix>")[0] and p.endswith("<fim_middle>")

    seen = []

    def fake_gen(spec, rev, prompts, decs, max_len, stop_ids):
        for q in prompts:
            seen.append(q)
            yield {"completion": "        return 7\nclass Junk:\n    pass\n", "token_ids": [1],
                   "token_logprobs": [0.0], "top_logprobs": [{}], "finish_reason": "stop",
                   "prompt_tokens": 1}  # fmt: skip

    tok = lambda s, add_special_tokens=True: types.SimpleNamespace(input_ids=[0] * 10)
    args = types.SimpleNamespace(context_chars=20_000, max_model_len=12_288,
                                 with_ctx=lambda t, p: p, scales={})
    shard = tmp_path / "s.jsonl"
    spec = types.SimpleNamespace(key="starcoder2-7b")
    todo = [(t, "p0", {"max_new_tokens": 1024, "fim_per_method": True}, "k1")]
    generate._generate_classes(todo, spec, "rev", tok, fake_gen, [0], args, shard, {})
    rec = json.loads(shard.read_text())
    assert len(rec["parts"]) == 2 and len(seen) == 2 and "return 7" in seen[1]
    cls = ast.parse(rec["completion"]).body[0]
    assert [type(n).__name__ for n in cls.body] == ["Expr", "Assign", "FunctionDef", "FunctionDef"]
    assert "Junk" not in rec["completion"]
