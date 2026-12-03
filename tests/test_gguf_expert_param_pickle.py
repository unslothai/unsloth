# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

import io
import pickle

import pytest
import torch

from unsloth.kernels import gguf_reference as ref
from unsloth.models import gguf_packed as gp


def _stack():
    cls = gp.gguf_expert_param_class()
    if cls is None:
        pytest.skip("this unsloth_zoo cannot keep GGUF expert stacks packed")
    ggml_type = ref.GGML_TYPE_IDS["Q8_0"]
    generator = torch.Generator().manual_seed(0)
    blocks = torch.randint(
        0, 256, (2, 8, ref.row_bytes(ggml_type, 64)), dtype = torch.uint8, generator = generator
    )
    # Each Q8_0 block starts with its fp16 scale: keep it finite.
    blocks.view(2, 8, -1, 34)[..., :2] = torch.tensor([1e-2], dtype = torch.float16).view(torch.uint8)
    return cls(blocks, ggml_type = ggml_type, packed_cols = 64)


def _check(loaded, stack):
    assert type(loaded).__name__ == "GgufExpertParam"
    assert (loaded.ggml_type, loaded.packed_cols) == (stack.ggml_type, stack.packed_cols)
    assert torch.equal(loaded.data, stack.data)
    torch.testing.assert_close(
        loaded.dequantize(dtype = torch.float32), stack.dequantize(dtype = torch.float32)
    )


def test_state_dict_with_a_gguf_expert_stack_round_trips_through_torch_save():
    stack = _stack()
    buffer = io.BytesIO()
    torch.save({"experts.down_proj": stack}, buffer)
    buffer.seek(0)
    _check(torch.load(buffer, weights_only = False)["experts.down_proj"], stack)


def test_a_fresh_interpreter_finds_the_class_by_name(monkeypatch):
    stack = _stack()
    data = pickle.dumps(stack)
    # A fresh interpreter has not built the class yet: unpickling must build it from the module attribute.
    gp.gguf_expert_param_class.cache_clear()
    monkeypatch.delitem(gp.__dict__, "GgufExpertParam", raising = False)
    try:
        loaded = pickle.loads(data)
        assert type(loaded) is gp.GgufExpertParam is gp.gguf_expert_param_class()
        _check(loaded, stack)
    finally:
        gp.gguf_expert_param_class.cache_clear()
