# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team.

"""torch 2.16 removed torch.jit.script, which transformers < 5.23 applies at import (DeBERTa-v2 and others)."""

import ast
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]


def _fix(monkeypatch, removed):
    tree = ast.parse((ROOT / "unsloth" / "import_fixes.py").read_text(encoding = "utf-8"))
    tree.body = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "fix_torch_jit_script_removed"
    ]
    assert tree.body
    import logging

    scope = {"logger": logging.getLogger(__name__)}
    exec(compile(tree, "import_fixes", "exec"), scope)
    if removed:
        # Set before deleting, so monkeypatch restores the old state.
        monkeypatch.setattr(torch.jit, "script", None, raising = False)
        del torch.jit.script
    scope["fix_torch_jit_script_removed"]()


def _run(code, *paths):
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(
            [*map(str, paths), str(ROOT), os.environ.get("PYTHONPATH", "")]
        ),
    }
    env.update(CUDA_VISIBLE_DEVICES = "", UNSLOTH_ALLOW_CPU = "1")
    return subprocess.run(
        [sys.executable, "-c", code],
        env = env,
        cwd = ROOT,
        capture_output = True,
        text = True,
        encoding = "utf-8",
        timeout = 600,
    )


def test_restored_script_leaves_a_function_as_it_is(monkeypatch):
    _fix(monkeypatch, removed = True)

    @torch.jit.script
    def double(x):
        return x * 2

    assert type(double).__name__ == "function"
    assert torch.equal(double(torch.ones(2)), torch.full((2,), 2.0))


def test_scripting_a_module_still_raises(monkeypatch):
    _fix(monkeypatch, removed = True)
    with pytest.raises(AttributeError, match = "torch.jit"):
        torch.jit.script(torch.nn.Linear(2, 2))


def test_nothing_changes_where_torch_has_it(monkeypatch):
    marker = object()
    monkeypatch.setattr(torch.jit, "script", marker, raising = False)
    _fix(monkeypatch, removed = False)
    assert torch.jit.script is marker


def test_studio_document_search_restores_it_without_importing_unsloth():
    code = """
import sys, torch
if hasattr(torch.jit, "script"):
    del torch.jit.script
from utils.transformers_backports import restore_torch_jit_script
restore_torch_jit_script()
from transformers.models.deberta_v2 import modeling_deberta_v2
assert torch.jit.script._unsloth_restored and "unsloth" not in sys.modules
print("LOADED")
"""
    out = _run(code, ROOT / "studio" / "backend")
    assert "LOADED" in out.stdout, out.stdout[-1500:] + out.stderr[-3000:]


def test_deberta_v2_trains_after_import_unsloth():
    code = """
import unsloth, torch
from transformers import DebertaV2Config, DebertaV2ForSequenceClassification
torch.manual_seed(0)
config = DebertaV2Config(vocab_size = 64, hidden_size = 32, num_hidden_layers = 2, num_attention_heads = 2,
    intermediate_size = 64, relative_attention = True, position_biased_input = False, pos_att_type = ["p2q", "p2k"])
model = DebertaV2ForSequenceClassification(config)
loss = model(input_ids = torch.randint(1, 64, (2, 8)), labels = torch.tensor([0, 1])).loss
loss.backward()
assert torch.isfinite(loss) and all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
print("TRAINED")
"""
    out = _run(code)
    assert "TRAINED" in out.stdout, out.stdout[-1500:] + out.stderr[-3000:]
