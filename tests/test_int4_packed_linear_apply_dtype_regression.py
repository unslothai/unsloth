"""Regression test: Int4PackedLinear._apply probes with current _int4_dtype rather than hardcoded bfloat16."""

import importlib.util
from types import SimpleNamespace

import torch
import torch.nn as nn


def _load_int4_mod():
    spec = importlib.util.spec_from_file_location(
        "_unsloth_int4_test", "unsloth/models/compressed_tensors_int4.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_int4_packed_linear_device_move_preserves_fp16_and_fp32_dtype():
    """Device-only moves (.to('cpu'), .cpu()) must preserve float16/float32 _int4_dtype."""
    mod = _load_int4_mod()
    for init_dtype in (torch.float16, torch.float32):
        layer = mod.make_int4_packed_linear(
            nn.Linear(32, 16, bias = False),
            SimpleNamespace(weights = SimpleNamespace(num_bits = 4, group_size = 32)),
            {"weight_packed": ((16, 4), torch.int32), "weight_scale": ((16, 1), init_dtype)},
            dtype = init_dtype,
            device = "cpu",
        )
        assert layer._int4_dtype == init_dtype
        layer.to(torch.device("cpu"))
        assert layer._int4_dtype == init_dtype
        layer.cpu()
        assert layer._int4_dtype == init_dtype

    layer.bfloat16()
    assert layer._int4_dtype == torch.bfloat16
    layer.float()
    assert layer._int4_dtype == torch.float32
