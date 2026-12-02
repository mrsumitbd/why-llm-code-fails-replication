"""The five study models (proposal, RG5 Models) and how to load them.

Revisions are pinned at download time: `python -m rg5.models download` resolves each
model's current commit on the Hub and writes it to `models.lock.json`. Every later
run reads the lock file, so generations and activations always come from the same
weights.
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path

LOCK_FILE = Path(os.environ.get("RG5_MODELS_LOCK", "models.lock.json"))


@dataclass(frozen=True)
class ModelSpec:
    key: str
    hf_id: str
    n_layers: int
    instruct: bool  # instruct models get the chat template; base models get raw completion
    gated: bool = False  # needs licence acceptance on the Hub before download
    open_training_data: bool = False  # RQ5(c) memorization analysis needs this
    fim: bool = False  # base model prompted fill-in-the-middle (prefix + suffix -> body)

    @property
    def layer_path(self) -> str:
        """Module path of the decoder blocks; the same for all five architectures."""
        return "model.layers"


MODELS: dict[str, ModelSpec] = {
    m.key: m
    for m in [
        ModelSpec("qwen25-coder-7b", "Qwen/Qwen2.5-Coder-7B-Instruct", 28, instruct=True),
        ModelSpec(
            "deepseek-coder-6.7b", "deepseek-ai/deepseek-coder-6.7b-instruct", 32, instruct=True
        ),
        ModelSpec("codellama-7b", "codellama/CodeLlama-7b-Instruct-hf", 32, instruct=True),
        ModelSpec(
            "starcoder2-7b",
            "bigcode/starcoder2-7b",
            32,
            instruct=False,
            open_training_data=True,
            fim=True,
        ),
        ModelSpec("llama31-8b", "meta-llama/Llama-3.1-8B-Instruct", 32, instruct=True, gated=True),
    ]
}


def get(key: str) -> ModelSpec:
    try:
        return MODELS[key]
    except KeyError:
        raise KeyError(f"unknown model {key!r}; choose from {sorted(MODELS)}") from None


def load_lock(path: Path = LOCK_FILE) -> dict[str, str]:
    """Map model key -> pinned Hub commit sha."""
    return json.loads(path.read_text()) if path.exists() else {}


def pinned_revision(key: str, path: Path = LOCK_FILE) -> str:
    lock = load_lock(path)
    if key not in lock:
        raise RuntimeError(
            f"{key} has no pinned revision in {path}; run `python -m rg5.models download` "
            "on a node with internet first"
        )
    return lock[key]


def download(keys: list[str], path: Path = LOCK_FILE) -> dict[str, str]:
    """Download weights into the HF cache and pin their commit. Needs internet (login node)."""
    from huggingface_hub import HfApi, snapshot_download

    api = HfApi()
    lock = load_lock(path)
    for key in keys:
        spec = get(key)
        sha = lock.get(key) or api.model_info(spec.hf_id).sha
        snapshot_download(
            spec.hf_id,
            revision=sha,
            allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt", "*.py", "*.tiktoken"],
        )
        lock[key] = sha
        path.write_text(json.dumps(lock, indent=2, sort_keys=True) + "\n")
        print(f"{key}: {spec.hf_id}@{sha}")
    return lock


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m rg5.models")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list")
    d = sub.add_parser("download")
    d.add_argument("keys", nargs="*", default=list(MODELS))
    args = p.parse_args(argv)
    if args.cmd == "list":
        lock = load_lock()
        for spec in MODELS.values():
            print(json.dumps({**asdict(spec), "revision": lock.get(spec.key)}))
    else:
        download(args.keys)


if __name__ == "__main__":
    main()
