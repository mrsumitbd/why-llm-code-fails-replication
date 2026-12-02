import io
import tarfile

from rg5.rq1.patching import counterfactual_prompt
from rg5.rq2 import patching


def _tar(tmp_path, files):
    p = tmp_path / "owner__name.tar"
    with tarfile.open(p, "w") as tf:
        for name, text in files.items():
            data = text.encode()
            info = tarfile.TarInfo(f"name/{name}")
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))
    return p


def test_read_and_find_definition(tmp_path):
    tar = _tar(
        tmp_path,
        {
            "pkg/a.py": "x = 1\nshutdown = None\n",
            "pkg/b.py": "class Server:\n    def shutdown(self):\n        pass\n",
            "tests/test_a.py": "def shutdown():\n    pass\n",
            ".venv/lib/c.py": "def shutdown():\n    pass\n",
            "README.md": "shutdown",
        },
    )
    files = patching.read_tar_sources(tar)
    assert [f for f, _ in files] == ["pkg/a.py", "pkg/b.py"]
    rel, snippet = patching.find_definition(files, "shutdown")
    assert rel == "pkg/b.py" and snippet.startswith("def shutdown(self):")  # def before assignment
    assert patching.find_definition(files, "missing") is None


def test_block_span_matches_counterfactual():
    prompt = "import os\n\ndef close(self):\n    pass\n"
    target = {"skeleton": "def close(self):\n"}
    cf = counterfactual_prompt(prompt, target, "pkg/b.py", "def shutdown(self):\n    pass")
    s0, s1 = patching.block_span(prompt, cf)
    assert cf[s0:s1].startswith("# Related code from pkg/b.py:")
    assert cf[:s0] + cf[s1:] == prompt
