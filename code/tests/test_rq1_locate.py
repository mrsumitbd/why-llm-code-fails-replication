from rg5.rq1.locate import candidate_tokens, focus, frames, map_to_completion

TB = """    def test_x():
>       run()

tests/test_a.py:5: 
_ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ 

    def run():
>       return cfg.load_yaml()
               ^^^^^^^^^^^^^
E       AttributeError: 'Cfg' object has no attribute 'load_yaml'

pkg/mod.py:12: AttributeError
"""


def test_frames_and_focus():
    fr = frames(TB)
    assert [(f["file"], f["line"]) for f in fr] == [("tests/test_a.py", 5), ("pkg/mod.py", 12)]
    printed, a, b = fr[-1]["span"]
    assert printed.strip().startswith(">") and b - a == len("cfg.load_yaml")
    text = "return cfg.load_yaml()"
    kind, s, e = focus("AttributeError", "'Cfg' object has no attribute 'load_yaml'", text, 7, 20)
    assert (kind, text[s:e]) == ("attr", "load_yaml")
    kind, s, e = focus(
        "TypeError", "Foo.__init__() got an unexpected keyword argument 'x'", "Foo(x=1)", 0, 8
    )
    assert (kind, "Foo(x=1)"[s:e]) == ("kwarg", "x")
    kind, s, e = focus("TypeError", "Foo.__init__() missing 1 required", "y = Foo()", 4, 9)
    assert (kind, "y = Foo()"[s:e]) == ("call", "Foo")


def test_map_to_completion_and_candidates():
    code = "def f(cfg):\n    return cfg.load_yaml()\n"
    gen = {"completion": "```python\ndef f(cfg):\n    return cfg.load_yaml()\n```"}
    m = map_to_completion(gen, code, 1, 15, 24)
    assert gen["completion"][m["char_start"] : m["char_end"]] == "load_yaml"
    toks = candidate_tokens(code)
    assert any(code.splitlines()[i][s:e] == "load_yaml" for i, s, e in toks["attr"])


def test_new_error_classes():
    from rg5.rq1.locate import error_class, first_divergence, syntax_error_at

    assert [error_class(x) for x in ("NameError", "TypeError", "KeyError", "AssertionError")] == [
        "name", "call", "value", "behaviour"]  # fmt: skip
    text = "x = undefined_helper(1)"
    kind, s, e = focus("NameError", "name 'undefined_helper' is not defined", text, 4, 23)
    assert (kind, text[s:e]) == ("name", "undefined_helper")
    code = "def f():\n    return g(\n"
    msg, idx, s, e = syntax_error_at(code)
    assert "never closed" in msg and code.splitlines()[idx][s:e] == "("
    code = "def f():\n    x = await g()\n"
    msg, idx, s, e = syntax_error_at(code)
    assert code.splitlines()[idx][s:e] == "await"
    gen, ref = "def f(a):\n    return a + 2\n", "def f(a):\n    return a + 1\n"
    idx, s, e = first_divergence(gen, ref)[0]
    assert gen.splitlines()[idx][s:e] == "2"


def test_control_matches_in_prompt_status():
    import random

    from rg5.rq1.locate import in_prompt, pick_control

    assert in_prompt(".load_yaml", "cfg.load_yaml()") and not in_prompt("load", "loader")

    def entry(tid, name, prompt):
        code = f"x = obj.{name}()"
        return {"model": "m", "target_id": tid, "granularity": "function", "n_lines": 1,
                "code": code, "gen": {"gen_key": tid, "completion": code, "prompt": prompt},
                "tokens": {"attr": [(0, 8, 8 + len(name))]}}  # fmt: skip

    pool = [entry("a", "seen", "def seen(): ..."), entry("b", "unseen", "nothing here")]
    case = {"model": "m", "target_id": "z", "granularity": "function", "kind": "attr",
            "line_index": 0, "n_lines": 1, "token_text": "made_up"}  # fmt: skip
    for seed in range(5):
        c = pick_control(case, pool, random.Random(seed), "a prompt without it")
        assert c["token_text"] == "unseen" and c["in_prompt_matched"] is True
    case["token_text"] = "known"
    c = pick_control(case, pool, random.Random(0), "def known(): ...")
    assert c["token_text"] == "seen"
