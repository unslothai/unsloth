# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""offload_layers leaves an empty stand-in for the packed bytes of a layer it holds in host RAM. The adapters of
such a GGUF or MXFP4 layer belong on the layer's device, not on "meta", where no step can run."""

from __future__ import annotations

import pytest
import torch
from torch import nn
import unsloth  # noqa: F401

from unsloth.kernels import multi_lora as ml

COLS, ROWS = 64, 32


def _layer(kind):
    if kind == "gguf":
        from unsloth.kernels import gguf_reference as ref
        from unsloth.models import gguf_packed

        q8 = ref.GGML_TYPE_IDS["Q8_0"]
        blocks = torch.randint(0, 256, (ROWS, ref.row_bytes(q8, COLS)), dtype = torch.uint8)
        # Each block of 32 starts with its scale: 0.0078 as float16.
        blocks.view(ROWS, -1, 34)[:, :, :2] = torch.tensor([0x00, 0x20], dtype = torch.uint8)
        return gguf_packed.UnslothGGUFLinear.from_packed(
            blocks, q8, COLS, ROWS, compute_dtype = torch.float32
        )
    from unsloth.models import mxfp4_compressed_linear as mx

    layer = mx.make_mxfp4_packed_linear(COLS, ROWS, bias = None, dtype = torch.float32)
    layer.weight_packed.data = torch.randint(0, 256, (ROWS, COLS // 2), dtype = torch.uint8)
    layer.weight_scale.data = torch.randint(120, 130, (ROWS, COLS // 32), dtype = torch.uint8)
    return layer


@pytest.mark.parametrize("kind", ["gguf", "mxfp4"])
def test_adapters_of_an_offloaded_packed_layer_train(kind):
    torch.manual_seed(0)
    model = nn.Module()
    model.q_proj = layer = _layer(kind)
    packed = layer.weight_packed.data
    layer.weight_packed.data = torch.empty(0, dtype = torch.uint8)
    assert ml.inject_multi_lora(model, ["q_proj"], num_adapters = 2, r = 4) == ["q_proj"]
    assert {p.device.type for p in model.parameters()} == {"cpu"}
    assert model.q_proj.scales.device.type == "cpu"

    layer.weight_packed.data = packed  # brought back for the layer's turn
    ml.set_multi_lora_batch(model, torch.tensor([0, 1]))
    x = torch.randn(2, COLS)
    out = model.q_proj(x)
    torch.testing.assert_close(out, x @ layer.dequantize_weight().t())  # B starts at zero
    out.sum().backward()
    assert all(b.grad is not None and b.grad.any() for b in model.q_proj.lora_B)
