# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import pytest
import torch


@pytest.fixture
def offload_cpu(monkeypatch):
    from unsloth.kernels import fp8_lora, int8_lora
    monkeypatch.setattr(fp8_lora, "_OFFLOAD_CPU_WEIGHTS", True)
    return fp8_lora, int8_lora


def _layer(rows = 128, cols = 256):
    torch.manual_seed(0)
    layer = torch.nn.Linear(cols, rows, bias = False, dtype = torch.bfloat16)
    layer.weight.requires_grad_(False)
    with torch.no_grad():
        layer.weight.uniform_(-1, 1)
    return layer


@pytest.mark.parametrize("edit", ["mul_", "add_"])
def test_offloaded_int8_16bit_fallback_follows_a_tracked_master_edit(offload_cpu, edit):
    # float32 activations take the 16-bit fallback; it must dequantize the edited master, not the old codes.
    fp8_lora, int8_lora = offload_cpu
    layer = _layer()
    state = int8_lora.attach_int8_lora_base(layer, offload = True)
    assert state is not None and state.offloaded
    x = torch.randn(4, 256, dtype = torch.float32)
    before = layer(x)
    with torch.no_grad():
        getattr(layer.weight, edit)(
            2.0
        )  # tracked in place edit (version bump), as a PEFT merge into the base
    after = layer(x)
    if edit == "mul_":
        torch.testing.assert_close(after, 2 * before, rtol = 2e-2, atol = 2e-2)
    else:
        assert not torch.allclose(after, before, rtol = 1e-3, atol = 1e-3)
        exact = torch.nn.functional.linear(x, layer.weight.detach().float())
        assert (after - exact).abs().max() < (before - exact).abs().max()
