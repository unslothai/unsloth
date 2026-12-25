# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

import types

import pytest
import torch
import torch.nn as nn

from unsloth.kernels import gguf_reference as ref
from unsloth.models import gguf_packed as gp

_Q4_K = ref.GGML_TYPE_IDS["Q4_K"]


class _Experts(nn.Module):
    def __init__(self, transposed, rows, cols):
        super().__init__()
        self.is_transposed = transposed
        # transformers' transposed stacks are (E, in, out).
        shape = (4, cols, rows) if transposed else (4, rows, cols)
        self.down_proj = nn.Parameter(torch.empty(shape), requires_grad = False)


class _Kernel:
    def supports(self, ggml_type):
        return ggml_type in ref.GGML_BLOCK


@pytest.fixture
def cut_everything(monkeypatch):
    fake = types.SimpleNamespace(ep_gguf_load_cut = lambda model, module: (0, 2, None))
    monkeypatch.setattr(gp, "_tp_native", lambda: fake)


@pytest.mark.parametrize("transposed", [False, True], ids = ["plain", "transposed"])
def test_cut_follows_the_packed_row_length(cut_everything, transposed):
    plan = {"experts.down_proj": _Q4_K}
    model = nn.Module()
    model.experts = _Experts(transposed, rows = 300, cols = 512)
    assert set(gp._expert_parallel_cuts(model, plan, _Kernel())) == {"experts"}
    # 300 input columns is not whole Q4_K blocks: the stack stays dense, so it is not cut.
    model.experts = _Experts(transposed, rows = 512, cols = 300)
    assert gp._expert_parallel_cuts(model, plan, _Kernel()) == {}


def test_a_stack_of_two_types_is_cut_too(cut_everything):
    plan = {"experts.down_proj": gp._halves_type(_Q4_K, ref.GGML_TYPE_IDS["Q8_0"])}
    model = nn.Module()
    model.experts = _Experts(False, rows = 300, cols = 512)
    assert set(gp._expert_parallel_cuts(model, plan, _Kernel())) == {"experts"}
    model.experts = _Experts(False, rows = 512, cols = 32)
    assert gp._expert_parallel_cuts(model, plan, _Kernel()) == {}
