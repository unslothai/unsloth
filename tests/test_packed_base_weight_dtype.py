# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""patch_peft_model's base checks (`_base_weight_dtype` / `_has_packed_base`, 7 per decoder layer) read a packed
GGUF base's dtype without decoding it: its `.weight` decodes the whole matrix on every read. CPU only."""

import os
import sys

import pytest
import torch
from torch import nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def _gguf_linear(
    out_features = 64,
    in_features = 256,
    type_name = "Q4_K",
    dtype = torch.float32,
):
    from test_gguf_packed_lora import _blocks

    from unsloth.kernels import gguf_reference as ref
    from unsloth.models import gguf_packed as gp

    return gp.UnslothGGUFLinear.from_packed(
        _blocks(type_name, out_features, in_features, 0),
        ref.GGML_TYPE_IDS[type_name],
        in_features,
        out_features,
        compute_dtype = dtype,
    )


class _LoraWrapped(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base_layer = base


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("type_name", ["Q4_K", "Q8_0"])
def test_packed_gguf_base_dtype_without_a_decode(monkeypatch, dtype, type_name):
    from unsloth.models import gguf_packed as gp
    from unsloth.models.llama import _base_weight_dtype, _has_packed_base

    base = _gguf_linear(type_name = type_name, dtype = dtype)
    decoded = []
    real = gp._effective_weight

    def counting(*args, **kwargs):
        out = real(*args, **kwargs)
        decoded.append(out.numel() * out.element_size())
        return out

    monkeypatch.setattr(gp, "_effective_weight", counting)
    for proj in (base, _LoraWrapped(base)):
        assert _base_weight_dtype(proj) == dtype
        assert not _has_packed_base(proj, proj, proj)
    assert decoded == [], f"{len(decoded)} full decodes, {sum(decoded)} bytes"
    # The dtype is the one `.weight` would have decoded to.
    assert base.weight.dtype == dtype


def test_tensor_parallel_reads_a_packed_gguf_base_without_a_decode(monkeypatch):
    """tp_native._weight gives the region / refusal checks the logical shape and dtype of a packed base: a meta
    stand-in, never a decode of the whole matrix."""
    from unsloth.models import gguf_packed as gp
    from unsloth.models import tp_native

    base = _gguf_linear(out_features = 64, in_features = 256, dtype = torch.float16)
    decoded = []
    real = gp._effective_weight
    monkeypatch.setattr(gp, "_effective_weight", lambda *a, **k: decoded.append(1) or real(*a, **k))
    for module in (base, _LoraWrapped(base)):
        weight, got = tp_native._weight(module)
        assert got is base
        assert tuple(weight.shape) == (64, 256) and weight.ndim == 2
        assert weight.dtype == torch.float16 and weight.device.type == "meta"
        assert tp_native._logical_shape(weight, got) == (64, 256)
        with pytest.raises(ValueError, match = "packed GGUF weights"):
            tp_native._refuse_base(
                "model.layers.0.self_attn.q_proj", module, weight, got, "colwise", 2
            )
    assert decoded == []
    # A dense Linear still hands back its own parameter.
    dense = nn.Linear(4, 4)
    assert tp_native._weight(dense) == (dense.weight, dense)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_packed_mxfp4_base_without_a_decode(monkeypatch, dtype):
    from unsloth.models import mxfp4_compressed_linear as mx
    from unsloth.models import tp_native
    from unsloth.models.llama import _base_weight_dtype, _has_packed_base

    base = mx.make_mxfp4_packed_linear(256, 64, dtype = dtype)
    base.weight_packed.data.zero_()
    base.weight_scale.data.fill_(127)
    decoded = []
    real = mx.dequantize_mxfp4_packed
    monkeypatch.setattr(
        mx, "dequantize_mxfp4_packed", lambda *a, **k: decoded.append(1) or real(*a, **k)
    )
    for proj in (base, _LoraWrapped(base)):
        assert _base_weight_dtype(proj) == dtype
        assert not _has_packed_base(proj)
        weight, got = tp_native._weight(proj)
        assert got is base and tuple(weight.shape) == (64, 256)
        assert weight.dtype == dtype and weight.device.type == "meta"
    assert decoded == []
    assert base.weight.dtype == dtype and tuple(base.weight.shape) == (64, 256)
