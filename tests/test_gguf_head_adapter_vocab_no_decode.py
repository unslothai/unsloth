# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Loading an adapter or resizing the vocabulary does not decode a packed GGUF lm_head more than needed.

Reading `.weight` on an UnslothGGUFOutputHead decodes the whole matrix (1.16 GiB for Qwen3-8B's head). The adapter
vocab check read it on every adapter load only for its row count, and resize_token_embeddings read it about seven
times while the packed blocks stayed resident."""

import pytest
import torch

from unsloth.models import gguf_packed_head as gph
from unsloth.models import loader as L
from tests.test_gguf_packed_lm_head import _load
from tests.test_gguf_packed_lora import _VOCAB, _new_gguf_path, _write_llama_gguf


@pytest.fixture
def packed(tmp_path, monkeypatch):
    _new_gguf_path()
    _write_llama_gguf(tmp_path / "tiny.gguf")
    model = _load(tmp_path, monkeypatch, True)
    assert isinstance(model.lm_head, gph.UnslothGGUFOutputHead)
    return model


@pytest.fixture
def decodes(monkeypatch):
    calls = []
    orig = gph.UnslothGGUFOutputHead.dequantize_weight

    def counted(self, *args, **kwargs):
        calls.append(self)
        return orig(self, *args, **kwargs)

    monkeypatch.setattr(gph.UnslothGGUFOutputHead, "dequantize_weight", counted)
    return calls


@pytest.mark.parametrize("rows", [None, _VOCAB])
def test_adapter_without_new_tokens_never_decodes_the_head(packed, decodes, monkeypatch, rows):
    monkeypatch.setattr(L, "_adapter_vocab_rows", lambda name, **kw: rows)
    assert L._grow_vocab_for_adapter(packed, "adapter") is False
    assert isinstance(packed.lm_head, gph.UnslothGGUFOutputHead)
    assert not decodes


def test_adapter_with_new_tokens_decodes_the_head_once(packed, decodes, monkeypatch):
    monkeypatch.setattr(L, "_adapter_vocab_rows", lambda name, **kw: _VOCAB + 8)
    assert L._grow_vocab_for_adapter(packed, "adapter") is True
    assert len(decodes) == 1
    assert packed.get_output_embeddings().weight.shape[0] == _VOCAB + 8
    assert packed.get_input_embeddings().weight.shape[0] == _VOCAB + 8


def test_vocab_resize_decodes_the_packed_head_once(packed, decodes):
    before = packed.lm_head.dequantize_weight(torch.float32)
    decodes.clear()
    L._resize_vocab(packed, _VOCAB + 16)
    assert len(decodes) == 1
    head = packed.get_output_embeddings()
    assert not isinstance(head, gph.UnslothGGUFOutputHead)
    assert "weight_packed" not in head._parameters
    assert head.weight.shape[0] == _VOCAB + 16
    assert torch.equal(head.weight[:_VOCAB].to(before.dtype), before)
