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
