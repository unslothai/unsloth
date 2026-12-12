# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""CPU regressions for Llama inference RMSNorm and cached decoder residuals."""

import ast
from pathlib import Path
from types import SimpleNamespace
from typing import Optional, Tuple

import pytest
import torch


@pytest.fixture(scope = "module")
def llama():
    # Load the real functions without importing Unsloth's accelerator backend.
    source = Path(__file__).resolve().parents[1] / "unsloth" / "models" / "llama.py"
    tree = ast.parse(source.read_text(encoding = "utf-8"), filename = str(source))
    names = {
        "fast_rms_layernorm_inference",
        "add_rms_layernorm_inference",
        "LlamaDecoderLayer_fast_forward",
    }
    functions = [
        node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names
    ]
    namespace = {
        "torch": torch,
        "torch_square": torch.square,
        "torch_mean": torch.mean,
        "Optional": Optional,
        "Tuple": Tuple,
        "fast_add_rms_layernorm_inference_ok": lambda *args: False,
        "fast_swiglu_inference": lambda mlp, x: mlp(x),
    }
    exec(compile(ast.Module(body = functions, type_ignores = []), str(source), "exec"), namespace)
    return SimpleNamespace(**{name: namespace[name] for name in names})


def _norm_and_input(dtype, weight_dtype = None):
    norm = SimpleNamespace(
        weight = torch.tensor([0.7, 1.3, -0.6, 1.5], dtype = weight_dtype or dtype),
        variance_epsilon = 1e-5,
    )
    # Exercise a strided input with both a nonzero row and a zero row.
    x = torch.tensor([[2.0, 0.0], [-3.0, 0.0], [5.0, 0.0], [7.0, 0.0]], dtype = dtype)
    return norm, x.T.unsqueeze(1)


def _reference_rms_norm(norm, x):
    x32 = x.float()
    inv_rms = torch.rsqrt(x32.square().mean(-1, keepdim = True) + norm.variance_epsilon)
    return ((x32 * inv_rms).to(x.dtype) * norm.weight).to(x.dtype)


@pytest.mark.parametrize(
    ("dtype", "weight_dtype"),
    [
        (torch.float32, torch.float32),
        (torch.bfloat16, torch.bfloat16),
        (torch.float16, torch.float16),
        (torch.bfloat16, torch.float32),
        (torch.float16, torch.float32),
    ],
)
def test_rms_norm_without_scratch_preserves_input(llama, dtype, weight_dtype):
    norm, x = _norm_and_input(dtype, weight_dtype)
    original = x.clone()

    out = llama.fast_rms_layernorm_inference(norm, x)

    torch.testing.assert_close(x, original, rtol = 0, atol = 0)
    assert out.data_ptr() != x.data_ptr()
    torch.testing.assert_close(out, _reference_rms_norm(norm, original), rtol = 0, atol = 0)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_rms_norm_with_scratch_updates_input_and_buffers(llama, dtype):
    norm, x = _norm_and_input(dtype)
    original = x.clone()
    squared = original.float().square()
    inv_rms = torch.rsqrt(squared.mean(-1, keepdim = True) + norm.variance_epsilon)
    xx = torch.empty_like(original, dtype = torch.float32)
    xx2 = torch.empty_like(xx)
    variance = torch.empty_like(inv_rms)

    out = llama.fast_rms_layernorm_inference(norm, x, XX = xx, XX2 = xx2, variance = variance)

    assert out is x
    torch.testing.assert_close(x, _reference_rms_norm(norm, original), rtol = 0, atol = 0)
    torch.testing.assert_close(xx, original.float() * inv_rms, rtol = 0, atol = 0)
    torch.testing.assert_close(xx2, squared, rtol = 0, atol = 0)
    torch.testing.assert_close(variance, inv_rms, rtol = 0, atol = 0)


def test_add_rms_norm_fallback_still_updates_input_without_scratch(llama):
    norm, x = _norm_and_input(torch.float32)
    residual = torch.full_like(x, 0.5)
    stream = x + residual

    out = llama.add_rms_layernorm_inference(norm, x, residual)

    assert out is x
    torch.testing.assert_close(x, _reference_rms_norm(norm, stream), rtol = 0, atol = 0)
    torch.testing.assert_close(residual, stream, rtol = 0, atol = 0)


def test_llama_cached_decoder_preserves_residuals(llama):
    input_norm, hidden_states = _norm_and_input(torch.float32)
    post_norm = SimpleNamespace(
        weight = input_norm.weight.flip(-1), variance_epsilon = input_norm.variance_epsilon
    )
    cache = (torch.empty(1), torch.empty(1))

    def attention(x):
        return 0.5 * x.flip(-1) + 0.25

    def mlp(x):
        return x * x.sigmoid()

    layer = SimpleNamespace(
        input_layernorm = input_norm,
        post_attention_layernorm = post_norm,
        self_attn = lambda hidden_states, **kwargs: (attention(hidden_states), None, cache),
        mlp = mlp,
        _flag_for_generation = True,
    )
    original = hidden_states.clone()
    stream = original + attention(_reference_rms_norm(input_norm, original))
    expected = stream + mlp(_reference_rms_norm(post_norm, stream))

    out, present_key_value = llama.LlamaDecoderLayer_fast_forward(
        layer, hidden_states, use_cache = True
    )

    torch.testing.assert_close(out, expected, rtol = 0, atol = 0)
    torch.testing.assert_close(hidden_states, original, rtol = 0, atol = 0)
    assert present_key_value is cache
