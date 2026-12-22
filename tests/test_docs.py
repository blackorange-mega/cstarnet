"""The code in the README and the documentation runs as printed."""
import re
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("page", ["README.md", "docs/tutorial.md", "docs/concepts.md"])
def test_code_blocks_run(page, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)                  # the tutorial saves a file
    torch.manual_seed(0)
    # the tutorial describes its data in words
    names = {"x": torch.randn(3, 20, 784), "y": torch.randint(0, 11, (3, 20))} if "tutorial" in page else {}
    blocks = re.findall(r"```python\n(.*?)```", (ROOT / page).read_text(encoding="utf-8"), re.S)
    assert blocks
    for block in blocks:
        exec(compile(block, page, "exec"), names)
