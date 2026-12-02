from rg5.rq1 import attend


def test_name():
    assert attend._name(".close") == "close"
    assert attend._name("foo(") is None
    assert attend._name("") is None


def test_occurrences_maps_char_starts_to_tokens():
    prompt = "x = self.close()\nclose_all(); y.close"
    # toy tokenization: whitespace/punct split with character offsets
    import re

    offs = [(m.start(), m.end()) for m in re.finditer(r"\w+|[^\w\s]", prompt)]
    pos = attend.occurrences(prompt, offs, "close")
    assert [prompt[offs[j][0] : offs[j][1]] for j in pos] == ["close", "close"]
    assert attend.occurrences(prompt, offs, None) == []


def test_occurrences_leading_space_tokens():
    prompt = "a foo b foo"
    offs = [(0, 1), (1, 5), (5, 7), (7, 11)]  # tokens carry their leading space
    assert attend.occurrences(prompt, offs, "foo") == [1, 3]
