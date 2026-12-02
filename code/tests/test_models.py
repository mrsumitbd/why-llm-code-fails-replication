import json

import pytest

from rg5 import models


def test_five_study_models():
    assert len(models.MODELS) == 5
    assert sum(not m.instruct for m in models.MODELS.values()) == 1  # StarCoder2 base
    assert [m.key for m in models.MODELS.values() if m.open_training_data] == ["starcoder2-7b"]


def test_unknown_model():
    with pytest.raises(KeyError, match="choose from"):
        models.get("gpt-5")


def test_pinned_revision_requires_lock(tmp_path):
    lock = tmp_path / "models.lock.json"
    with pytest.raises(RuntimeError, match="no pinned revision"):
        models.pinned_revision("qwen25-coder-7b", lock)
    lock.write_text(json.dumps({"qwen25-coder-7b": "abc123"}))
    assert models.pinned_revision("qwen25-coder-7b", lock) == "abc123"
