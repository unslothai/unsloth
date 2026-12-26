# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""A model without head_dim 512 layers loads without the kernel file, whose Triton autotuners need a GPU driver."""

import ast
import sys
from pathlib import Path

import pytest
import torch

import unsloth  # noqa: F401
from unsloth.models import vision

KERNEL = "unsloth.kernels.large_head_attention"


class _Attention(torch.nn.Module):
    def __init__(self, head_dim):
        super().__init__()
        self.head_dim = head_dim


@pytest.mark.parametrize("head_dim", [64, None, torch.ones(2)], ids = ["small", "none", "tensor"])
def test_other_head_dims_do_not_import_the_kernel(monkeypatch, head_dim):
    monkeypatch.setitem(sys.modules, KERNEL, None)  # an import of it now raises
    assert vision._patch_large_head_attention(torch.nn.Sequential(_Attention(head_dim))) is False


def test_head_dim_512_still_imports_it(monkeypatch):
    monkeypatch.setitem(sys.modules, KERNEL, None)
    monkeypatch.delattr(sys.modules["unsloth.kernels"], "large_head_attention", raising = False)
    with pytest.raises(ModuleNotFoundError, match = "large_head_attention"):
        vision._patch_large_head_attention(torch.nn.Sequential(_Attention(512)))


def test_both_files_name_the_same_head_dims():
    source = Path(vision.__file__).parents[1] / "kernels" / "large_head_attention.py"
    values = [
        ast.literal_eval(node.value)
        for node in ast.parse(source.read_text(encoding = "utf-8")).body
        if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == "_SUPPORTED_HEAD_DIMS"
    ]
    assert values == [vision._LARGE_HEAD_DIMS]
