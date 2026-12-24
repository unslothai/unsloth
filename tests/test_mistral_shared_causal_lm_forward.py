# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Mistral runs the shared causal LM forward: the attention layer alone applies the sliding window, so
inputs_embeds, overlength input and padding-free evaluation behave as on Llama."""

import types

import pytest
import torch
from transformers import MistralConfig, MistralForCausalLM

import unsloth.models.llama as L
import unsloth.models.mistral as M
from unsloth.utils import attention_dispatch as ad
from unsloth_zoo.hf_utils import set_dtype_in_config

WINDOW = 4


@pytest.fixture(autouse = True)
def no_xformers(monkeypatch):
    # Each module binds the flag at import.
    for module in (L, M, ad):
        monkeypatch.setattr(module, "HAS_XFORMERS", False)


class _Rotary(torch.nn.Module):
    def __init__(
        self,
        dim,
        rows = 64,
    ):
        super().__init__()
        inv_freq = 1.0 / 10000.0 ** (torch.arange(0, dim, 2).float() / dim)
        freqs = torch.outer(torch.arange(rows).float(), inv_freq)
        emb = torch.cat((freqs, freqs), dim = -1)
        self.cos, self.sin = emb.cos(), emb.sin()

    def extend_rope_embedding(
        self,
        x,
        seq_len,
        materialize_len = None,
    ):
        pass

    def get_cached(
        self,
        seq_len,
        device_index = None,
    ):
        return self.cos[:seq_len], self.sin[:seq_len]


def _bind(module, forward):
    module.forward = types.MethodType(forward, module)


def _model(max_seq_length = 64):
    """A one-layer CPU Mistral on Unsloth's fast forwards: a token sees exactly the last WINDOW tokens."""
    config = MistralConfig(
        vocab_size = 64,
        hidden_size = 32,
        intermediate_size = 64,
        num_hidden_layers = 1,
        num_attention_heads = 4,
        num_key_value_heads = 2,
        sliding_window = WINDOW,
    )
    torch.manual_seed(0)
    model = MistralForCausalLM(config).float().eval()
    set_dtype_in_config(model.config, torch.float32)
    model.max_seq_length = model.model.max_seq_length = max_seq_length
    model.model.rotary_emb = _Rotary(dim = 8)
    _bind(model, M.MistralForCausalLM_fast_forward)
    _bind(model.model, L.LlamaModel_fast_forward)
    for layer in model.model.layers:
        _bind(layer, L.LlamaDecoderLayer_fast_forward)
        _bind(layer.self_attn, M.MistralAttention_fast_forward)
        layer.self_attn.rotary_emb = model.model.rotary_emb
    return model


def _logits(model, **kwargs):
    with torch.no_grad():
        return model(use_cache = False, **kwargs).logits


@pytest.mark.parametrize("training", [False, True], ids = ["eval", "train"])
def test_inputs_embeds_match_input_ids(training):
    model = _model().train(training)
    ids = torch.arange(1, 11)[None]
    embeds = model.model.embed_tokens(ids).detach()
    torch.testing.assert_close(_logits(model, inputs_embeds = embeds), _logits(model, input_ids = ids))


def test_unpadded_overlength_eval_is_truncated():
    model = _model(max_seq_length = 8)
    ids = torch.arange(1, 13)[None]
    torch.testing.assert_close(_logits(model, input_ids = ids), _logits(model, input_ids = ids[:, :8]))


def test_padding_free_eval_keeps_samples_apart():
    # TRL's padding-free DPO flattens chosen + rejected into one row with reset position_ids only.
    model = _model()
    first, second = 5, 6
    ids = torch.arange(1, 1 + first + second)[None]
    reset = torch.cat([torch.arange(first), torch.arange(second)])[None]
    packed = _logits(model, input_ids = ids, position_ids = reset)[:, first:]
    alone = _logits(model, input_ids = ids[:, first:], position_ids = torch.arange(second)[None])
    joined = _logits(model, input_ids = ids, position_ids = torch.arange(first + second)[None])[
        :, first:
    ]
    assert not torch.allclose(
        joined, alone, atol = 1e-4
    ), "the samples no longer interact when joined"
    torch.testing.assert_close(packed, alone)


@pytest.mark.parametrize("pad", [None, 0, 3], ids = ["no_mask", "all_ones", "left_padded"])
def test_eval_prefill_sees_exactly_the_window(pad):
    model = _model()
    length = 10
    ids = torch.arange(1, 1 + length)[None]
    kwargs = {}
    if pad is not None:
        kwargs["attention_mask"] = (torch.arange(length) >= pad).long()[None]

    def last_logits(changed = None):
        row = ids.clone()
        if changed is not None:
            row[0, changed] = 60
        return _logits(model, input_ids = row, **kwargs)[0, -1]

    reference = last_logits()
    torch.testing.assert_close(last_logits(length - 1 - WINDOW), reference)
    assert not torch.allclose(last_logits(length - WINDOW), reference, atol = 1e-4)


@pytest.fixture
def mask_as_on_cuda(monkeypatch):
    # transformers opens fully masked rows to every key on CUDA and XPU only.
    prepare = L._prepare_4d_causal_attention_mask_for_sdpa

    def as_on_cuda(*args, **kwargs):
        mask = prepare(*args, **kwargs)
        return L.AttentionMaskConverter._unmask_unattended(mask, torch.finfo(mask.dtype).min)

    monkeypatch.setattr(L, "_prepare_4d_causal_attention_mask_for_sdpa", as_on_cuda)


def test_left_padded_eval_predicts_the_first_token_without_seeing_it(mask_as_on_cuda):
    model = _model()
    pad, length = 3, 10
    mask = (torch.arange(length) >= pad).long()[None]
    ids = torch.arange(1, 1 + length)[None]
    changed = ids.clone()
    changed[0, pad:] += 20
    rows = [_logits(model, input_ids = x, attention_mask = mask)[0, pad - 1] for x in (ids, changed)]
    torch.testing.assert_close(*rows)


def test_right_padded_eval_keeps_the_prompt_visible_to_the_last_pad(mask_as_on_cuda):
    # generate() takes the next token from the last position, a pad here.
    model = _model()
    real, length = 8, 10
    mask = (torch.arange(length) < real).long()[None]
    ids = torch.arange(1, 1 + length)[None]
    changed = ids.clone()
    changed[0, real - 1] = 60
    rows = [_logits(model, input_ids = x, attention_mask = mask)[0, -1] for x in (ids, changed)]
    assert not torch.allclose(*rows, atol = 1e-4)


@pytest.mark.parametrize("length", [WINDOW, 10], ids = ["inside_window", "past_window"])
def test_fp32_eval_is_not_downcast_for_flash_attention(monkeypatch, length):
    model = _model()
    ids = torch.arange(1, 1 + length)[None]
    reference = _logits(model, input_ids = ids)

    def fail(*args, **kwargs):
        raise AssertionError("FlashAttention only takes 16-bit inputs")

    run_attention = M.run_attention

    def on_flash(config, **kwargs):
        # As selected on CUDA with FlashAttention installed.
        config.backend = ad.FLASH_DENSE
        return run_attention(config = config, **kwargs)

    monkeypatch.setattr(ad, "flash_attn_func", fail, raising = False)
    monkeypatch.setattr(M, "run_attention", on_flash)
    torch.testing.assert_close(_logits(model, input_ids = ids), reference)
