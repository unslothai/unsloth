# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Deciding where the input embeddings go never decodes a packed GGUF lm_head or packed Linear.

Reading `.weight` on an UnslothGGUFLinear decodes the whole matrix; for Qwen3.8-27B's 248k x 5120 head that is a
2.37 GiB allocation, which ran out of memory on a 22 GB L4 while the load checked whether the head shares the
input embedding."""

import numpy as np
import pytest
import torch

import unsloth  # noqa: F401
from unsloth.kernels import gguf_reference as ref
from unsloth.models import gguf_packed as gp
from unsloth.models import vision as V


def _gguf_linear(out_features = 64, in_features = 256):
    t = ref.GGML_TYPE_IDS["Q8_0"]
    elems, size = ref.GGML_BLOCK[t]
    raw = np.zeros((out_features * in_features // elems, size), dtype = np.uint8)
    packed = torch.from_numpy(raw.reshape(out_features, ref.row_bytes(t, in_features)).copy())
    return gp.UnslothGGUFLinear.from_packed(packed, t, in_features, out_features)


class _Model(torch.nn.Module):
    def __init__(self, extra_rows = 0):
        super().__init__()
        self.embed = torch.nn.Embedding(1000, 256)
        self.q_proj = _gguf_linear(256, 256)
        self.lm_head = _gguf_linear(1000, 256)
        if extra_rows:
            self.per_layer = torch.nn.Embedding(extra_rows, 256)

    def get_input_embeddings(self):
        return self.embed

    def get_output_embeddings(self):
        return self.lm_head


@pytest.fixture
def no_decode(monkeypatch):
    calls = []

    def decode(self, dtype = None):
        calls.append(self)
        raise AssertionError("a packed GGUF weight was decoded")

    monkeypatch.setattr(gp.UnslothGGUFLinear, "dequantize_weight", decode)
    return calls


def test_input_side_embeddings_never_decodes(no_decode, monkeypatch):
    monkeypatch.setattr(V, "_EXTRA_EMBEDDING_MIN_BYTES", 1)
    model = _Model(extra_rows = 64)
    found, out_embed = V._input_side_embeddings(model)
    assert found == [model.embed, model.per_layer] and out_embed is model.lm_head
    assert not no_decode


def test_head_weight_is_the_stored_blocks_for_a_packed_head(no_decode):
    model = _Model()
    head = V._head_weight_no_decode(model.lm_head)
    assert head is model.lm_head.weight_packed
    assert not V._embeddings_are_tied(model.embed, model.lm_head)
    plain = torch.nn.Linear(4, 4)
    assert V._head_weight_no_decode(plain) is plain.weight
    assert V._head_weight_no_decode(None) is None
    assert not no_decode


def test_offloaded_packed_head_reports_its_home(no_decode):
    model = _Model()
    model.lm_head.__dict__["_unsloth_gguf_packed_home"] = torch.device("meta")
    try:
        assert V._head_weight_no_decode(model.lm_head).device.type == "meta"
    finally:
        model.lm_head.__dict__.pop("_unsloth_gguf_packed_home")
    assert not no_decode


def test_spare_embedding_offload_never_decodes(no_decode, monkeypatch):
    moved = []
    monkeypatch.setattr(
        V, "offload_input_embedding", lambda model, candidates: moved.append(candidates) or 1
    )
    monkeypatch.setattr(V, "is_distributed", lambda: False)
    model = _Model()
    V.offload_spare_embeddings(model, require_frozen = False)
    assert not no_decode


def test_offload_hooks_never_decode_the_head_per_lookup(no_decode):
    model = _Model()
    V._install_offload_embedding_hooks(model.embed, model.lm_head, torch.device("cpu"))
    out = model.embed(torch.tensor([[1, 2, 3]]))
    assert out.shape == (1, 3, 256) and out.device.type == "cpu"
    assert not no_decode
