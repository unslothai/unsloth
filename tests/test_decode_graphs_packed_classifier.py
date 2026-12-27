# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""ROCm decode graph default: packed linears are classified without reading (decoding) `weight`."""

import numpy as np
import pytest
import torch

import unsloth  # noqa: F401
import unsloth.models._decode_graphs as G
from unsloth.kernels import gguf_reference as ref
from unsloth.models import gguf_packed as gp


def _gguf_linear(out_features = 64, in_features = 256):
    t = ref.GGML_TYPE_IDS["Q8_0"]
    elems, size = ref.GGML_BLOCK[t]
    raw = np.zeros((out_features * in_features // elems, size), dtype = np.uint8)
    packed = torch.from_numpy(raw.reshape(out_features, ref.row_bytes(t, in_features)).copy())
    return gp.UnslothGGUFLinear.from_packed(packed, t, in_features, out_features)


def _model(q_proj):
    m = torch.nn.Module()
    m.layers = torch.nn.ModuleList([torch.nn.Module()])
    lora = torch.nn.Module()
    lora.base_layer = q_proj
    m.layers[0].q_proj = lora
    m.layers[0].o_proj = torch.nn.Linear(8, 8, bias = False).to(torch.bfloat16)
    return m


@pytest.fixture
def rocm(monkeypatch):
    monkeypatch.setattr(G, "ENABLED", None)
    monkeypatch.delenv("UNSLOTH_DECODE_CUDA_GRAPHS", raising = False)
    monkeypatch.setattr(torch.version, "hip", "7.1.0", raising = False)
    monkeypatch.setattr(G, "_rocm_16bit_ok", lambda index: True)
    monkeypatch.setattr(G, "_rocm_nf4_ok", lambda index: True)
    return monkeypatch


def test_packed_gguf_is_not_plain_16bit_and_never_decoded(rocm):
    calls = {"n": 0}
    real = gp.UnslothGGUFLinear.dequantize_weight

    def counting(self, *a, **k):
        calls["n"] += 1
        return real(self, *a, **k)

    rocm.setattr(gp.UnslothGGUFLinear, "dequantize_weight", counting)
    model = _model(_gguf_linear())
    assert G.default_covers(model) is False
    assert calls["n"] == 0


def test_weight_property_module_is_not_read(rocm):
    reads = {"n": 0}

    class Computed(torch.nn.Module):
        @property
        def weight(self):
            reads["n"] += 1
            return torch.zeros(8, 8, dtype = torch.bfloat16)

    assert G.default_covers(_model(Computed())) is False
    assert reads["n"] == 0


def test_plain_16bit_projections_still_measured(rocm):
    model = _model(torch.nn.Linear(8, 8, bias = False).to(torch.float16))
    assert G._card(model.layers[0].q_proj) is None
    rocm.setattr(G, "_card", lambda proj: 0)
    assert G.default_covers(model) is True
