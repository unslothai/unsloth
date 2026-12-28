# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""tests/_shared/collection_effects.py: a file of tests/version_compat that pretends a GPU keeps that to its own tests."""

import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")

_SHARED = Path(__file__).resolve().parent / "_shared"

_PRETENDS = """
import os
os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")
import torch
torch.cuda.device_count = lambda: 77
torch.cuda.pretended = True
torch.cuda.empty_cache = lambda: None
torch.cuda.is_available = lambda: True
torch.cuda.is_bf16_supported = lambda *a, **k: True
def seed():
    pass
seed.__module__ = "unsloth.import_fixes"
torch.cuda.seed = seed

def test_inside():
    from transformers.utils import is_torch_bf16_gpu_available
    assert is_torch_bf16_gpu_available()
    assert os.environ["TORCHDYNAMO_DISABLE"] == "1" and torch.cuda.device_count() == 77 and torch.cuda.pretended
    os.environ = os.environ.copy()  # importing unsloth replaces it as well
"""

_OUTSIDE = """
import os, torch

def patched_between():
    pass
patched_between = vars(torch.cuda).setdefault("_patched_between", patched_between)

def test_outside():
    assert "TORCHDYNAMO_DISABLE" not in os.environ
    assert torch.cuda.device_count() != 77 and not hasattr(torch.cuda, "pretended")
    if "after" in __file__:
        assert torch.cuda.seed.__module__ == "unsloth.import_fixes"
        assert torch.cuda.empty_cache is patched_between
    torch.cuda.empty_cache = patched_between
    from transformers.utils import is_torch_bf16_gpu_available as bf16  # keeps its first answer
    assert bf16() == getattr(bf16, "__wrapped__", bf16)()
"""


def test_what_a_file_changes_while_loading_stays_with_its_own_tests(tmp_path, monkeypatch):
    monkeypatch.delenv("TORCHDYNAMO_DISABLE", raising = False)
    folder = tmp_path / "compat"
    folder.mkdir()
    (folder / "conftest.py").write_text(
        f"import sys\nsys.path.insert(0, {str(_SHARED)!r})\n"
        "from collection_effects import _what_the_file_changed_while_loading, pytest_make_collect_report\n",
        encoding = "utf-8",
    )
    (folder / "test_pretends.py").write_text(_PRETENDS, encoding = "utf-8")
    for name in ("test_a_before.py", "test_z_after.py"):
        (tmp_path / name).write_text(_OUTSIDE, encoding = "utf-8")
    files = ["test_a_before.py", "compat/test_pretends.py", "test_z_after.py"]
    run = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", *files],
        cwd = tmp_path,
        capture_output = True,
        text = True,
    )
    assert run.returncode == 0 and "3 passed" in run.stdout, run.stdout + run.stderr
