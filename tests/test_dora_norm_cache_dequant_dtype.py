# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

# A packed weight's dequantized dtype comes from weight.quant_state.dtype, which can change in place (bitsandbytes
# reads it on every dequantize; dtype patching writes it). The cached DoRA norm must not survive that change.

import importlib.util
import os
import sys
import types

import pytest
import torch

pytest.importorskip("peft")
from peft.tuners.lora import dora as peft_dora  # noqa: E402

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_PATH = os.path.join(_ROOT, "unsloth", "kernels", "dora.py")
_D_IN, _D_OUT, _R = 32, 24, 4


@pytest.fixture
def dora_mod(monkeypatch):
    original = peft_dora.DoraLinearLayer.forward
    original = getattr(original, "_unsloth_original", original)
    monkeypatch.setattr(peft_dora.DoraLinearLayer, "forward", original)
    for name in (
        "UNSLOTH_DORA_FACTORED_NORM",
        "UNSLOTH_DORA_PEEK_NORM_CACHE",
        "UNSLOTH_DORA_NORM_CACHE",
    ):
        monkeypatch.delenv(name, raising = False)
    spec = importlib.util.spec_from_file_location("_unsloth_kernels_dora_qdtype", _PATH)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    assert mod.patch_peft_dora_factored_norm()
    calls = [0]

    def fake_dequantize(module):
        # Stand-in for bitsandbytes: the packed bytes never change, the output dtype follows quant_state.dtype.
        calls[0] += 1
        return module._master.to(module.weight.quant_state.dtype)

    monkeypatch.setattr(peft_dora, "dequantize_module_weight", fake_dequantize)
    mod._test_dequant_calls = calls
    yield mod


def _setup():
    g = torch.Generator().manual_seed(0)
    base = torch.nn.Module()
    base._master = torch.randn(_D_OUT, _D_IN, generator = g)
    packed = torch.nn.Parameter(
        torch.randint(0, 255, (_D_OUT * _D_IN // 2, 1), generator = g, dtype = torch.uint8),
        requires_grad = False,
    )
    packed.quant_state = types.SimpleNamespace(dtype = torch.bfloat16)
    base.weight = packed
    base.bias = None
    lora_A = torch.nn.Linear(_D_IN, _R, bias = False)
    lora_B = torch.nn.Linear(_R, _D_OUT, bias = False)
    with torch.no_grad():
        lora_A.weight.copy_(torch.randn(_R, _D_IN, generator = g) * 0.1)
        lora_B.weight.copy_(torch.randn(_D_OUT, _R, generator = g) * 0.1)
    layer = peft_dora.DoraLinearLayer(fan_in_fan_out = False)
    layer.weight = torch.nn.Parameter(torch.rand(_D_OUT, generator = g) + 0.5)
    x = torch.randn(3, _D_IN, generator = g)
    return base, lora_A, lora_B, layer, x


def _forward(base, lora_A, lora_B, layer, x):
    weight = base._master.to(base.weight.quant_state.dtype).to(x.dtype)
    base_result = x @ weight.t()
    return layer(
        x,
        lora_A = lora_A,
        lora_B = lora_B,
        scaling = 2.0,
        base_layer = base,
        base_result = base_result,
    )


@pytest.mark.parametrize("new_dtype", [torch.float32, torch.float16])
def test_quant_state_dtype_change_misses_the_norm_cache(dora_mod, new_dtype):
    mod = dora_mod
    base, lora_A, lora_B, layer, x = _setup()
    _forward(base, lora_A, lora_B, layer, x)  # warm: bf16 dequant, cached norm
    warm = mod._test_dequant_calls[0]
    _forward(base, lora_A, lora_B, layer, x)
    assert mod._test_dequant_calls[0] == warm, "warm call should skip the dequantize"

    base.weight.quant_state.dtype = new_dtype  # in place: same packed tensor, pointer and version
    got = _forward(base, lora_A, lora_B, layer, x)
    dequants = mod._test_dequant_calls[0] - warm

    mod._NORM_CACHE = False
    try:
        want = _forward(base, lora_A, lora_B, layer, x)
    finally:
        mod._NORM_CACHE = True
    assert torch.equal(got, want), f"stale norm: max abs diff {(got - want).abs().max().item():.3e}"
    # float32 falls back to PEFT's forward, which dequantizes a second time.
    assert dequants >= 1, "a new dequant dtype must dequantize again"


def test_unchanged_quant_state_dtype_still_hits(dora_mod):
    mod = dora_mod
    base, lora_A, lora_B, layer, x = _setup()
    _forward(base, lora_A, lora_B, layer, x)
    warm = mod._test_dequant_calls[0]
    base.weight.quant_state.dtype = torch.bfloat16  # same value rewritten
    for _ in range(3):
        _forward(base, lora_A, lora_B, layer, x)
    assert mod._test_dequant_calls[0] == warm
