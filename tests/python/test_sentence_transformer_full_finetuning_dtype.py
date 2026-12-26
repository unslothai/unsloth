# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Full finetuning of an embedding model must not train float16 weights: on a card without bfloat16
(T4, V100, RTX 20) fp16 = True stopped with "Attempting to unscale FP16 gradients"."""

import pytest
import torch


class _Loaded(Exception):
    pass


def _load_dtype(monkeypatch, tmp_path, bf16, **kwargs):
    """The dtype FastSentenceTransformer asks for; stops before any weight is read."""
    sentence_transformers = pytest.importorskip("sentence_transformers")
    pytest.importorskip("unsloth")
    from transformers import BertConfig
    from unsloth import FastSentenceTransformer
    from unsloth.models import sentence_transformer as module

    BertConfig(
        vocab_size = 64,
        hidden_size = 16,
        num_hidden_layers = 1,
        num_attention_heads = 2,
        intermediate_size = 24,
    ).save_pretrained(tmp_path)
    seen = {}

    def load(
        *args,
        model_kwargs = None,
        **rest,
    ):
        seen.update(model_kwargs)
        raise _Loaded

    monkeypatch.setattr(sentence_transformers, "SentenceTransformer", load)
    monkeypatch.setattr(module, "SentenceTransformer", load, raising = False)
    monkeypatch.setattr(module, "is_bfloat16_supported", lambda *a, **k: bf16)
    with pytest.raises(_Loaded):
        FastSentenceTransformer.from_pretrained(str(tmp_path), **kwargs)
    return seen["torch_dtype"]


@pytest.mark.parametrize("dtype", [None, torch.float16, torch.bfloat16])
def test_full_finetuning_without_bf16_loads_float32(monkeypatch, tmp_path, capsys, dtype):
    loaded = _load_dtype(monkeypatch, tmp_path, False, full_finetuning = True, dtype = dtype)
    assert loaded == torch.float32
    assert "upcast weights to float32" in capsys.readouterr().out


def test_lora_without_bf16_keeps_float16(monkeypatch, tmp_path):
    assert _load_dtype(monkeypatch, tmp_path, False) == torch.float16


def test_full_finetuning_with_bf16_keeps_bfloat16(monkeypatch, tmp_path):
    assert _load_dtype(monkeypatch, tmp_path, True, full_finetuning = True) == torch.bfloat16
