# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Caller caches and assisted decoding must not be forced into a static cache."""

import types

import pytest
import torch

import unsloth.models.vision as vision


def _model():
    from transformers import LlamaConfig, LlamaForCausalLM

    config = LlamaConfig(
        num_hidden_layers = 2,
        hidden_size = 32,
        intermediate_size = 64,
        num_attention_heads = 2,
        num_key_value_heads = 1,
        vocab_size = 64,
    )
    torch.manual_seed(0)
    model = LlamaForCausalLM(config).eval()
    model._old_generate = model.generate
    model.generate = types.MethodType(vision.unsloth_base_fast_generate, model)
    return model


@pytest.mark.parametrize(
    "case", ["past_key_values", "prompt_lookup_num_tokens", "generation_config"]
)
def test_caller_cache_and_assisted_decoding_match_transformers(case):
    model = _model()
    history = torch.randint(3, 64, (1, 8), generator = torch.Generator().manual_seed(0))
    ids = torch.cat([history, history[:, :4]], 1)
    kwargs = dict(
        attention_mask = torch.ones_like(ids), max_new_tokens = 6, do_sample = False, pad_token_id = 0
    )

    def run(generate):
        extra = {"prompt_lookup_num_tokens": 3}
        if case == "past_key_values":
            with torch.no_grad():
                extra = {
                    "past_key_values": model(input_ids = history, use_cache = True).past_key_values
                }
        elif case == "generation_config":
            from transformers import GenerationConfig
            extra = {"generation_config": GenerationConfig(prompt_lookup_num_tokens = 3)}
        return generate(input_ids = ids, **kwargs, **extra)

    torch.testing.assert_close(run(model.generate), run(model._old_generate), rtol = 0, atol = 0)


def test_kwarg_none_overrides_config_lookup_and_keeps_static_cache():
    model = _model()
    model.generation_config.prompt_lookup_num_tokens = 3
    seen = {}
    old = model._old_generate

    def spy(*args, **kw):
        seen.update(kw)
        return old(*args, **kw)

    model._old_generate = spy
    ids = torch.randint(3, 64, (1, 8), generator = torch.Generator().manual_seed(0))
    model.generate(input_ids = ids, max_new_tokens = 2, do_sample = False, prompt_lookup_num_tokens = None)
    assert seen["cache_implementation"] == "static"


def _gemma3():
    from transformers import Gemma3ForCausalLM, Gemma3TextConfig

    config = Gemma3TextConfig(
        num_hidden_layers = 4,
        hidden_size = 32,
        intermediate_size = 64,
        num_attention_heads = 4,
        num_key_value_heads = 2,
        head_dim = 8,
        query_pre_attn_scalar = 8,
        vocab_size = 64,
        initializer_range = 0.3,
        sliding_window = 8,
        layer_types = ["full_attention", "sliding_attention"] * 2,
    )
    torch.manual_seed(0)
    model = Gemma3ForCausalLM(config).eval()
    model.generation_config.eos_token_id = None
    model._old_generate = model.generate
    model.generate = types.MethodType(vision.unsloth_base_fast_generate, model)
    return model


@pytest.mark.parametrize("length", [5, 20])
def test_a_returned_cache_continues_when_the_first_layer_does_not_slide(length):
    """transformers 4.57 does not count the all-zero rows of padding in a full-attention layer."""
    from unsloth.models._cache_kwarg import output_cache

    model = _gemma3()
    ids = torch.randint(3, 64, (2, length))
    mask = torch.ones_like(ids)
    ids[0, :3] = mask[0, :3] = 0
    kwargs = dict(
        max_new_tokens = 6,
        do_sample = False,
        pad_token_id = 0,
        return_dict_in_generate = True,
        output_logits = True,
    )
    out = model.generate(input_ids = ids, attention_mask = mask, **kwargs)
    ids = torch.cat([out.sequences, torch.randint(3, 64, (2, 4))], 1)
    mask = torch.cat([mask, mask.new_ones(2, 10)], 1)
    more = model.generate(
        input_ids = ids, attention_mask = mask, past_key_values = output_cache(out), **kwargs
    )
    fresh = model._old_generate(input_ids = ids, attention_mask = mask, **kwargs)
    torch.testing.assert_close(torch.stack(more.logits), torch.stack(fresh.logits))


@pytest.mark.parametrize("length", [5, 20])
def test_ring_ordered_windows_are_put_back_in_order(monkeypatch, length):
    """Newer transformers keep position p of a sliding layer in slot p % window."""
    from unsloth.models._cache_kwarg import output_cache

    model = _gemma3()
    ids = torch.randint(3, 64, (1, length))
    out = model.generate(
        input_ids = ids, max_new_tokens = 6, do_sample = False, return_dict_in_generate = True
    )
    cache = output_cache(out)
    want = vision._continue_generated_cache(model, cache).layers
    ring = [layer for layer in cache.layers if layer.is_sliding]
    for layer in ring:
        seen, window = int(layer.get_seq_length()), layer.keys.shape[2]
        assert window == 8 < seen
        layer.keys = layer.keys.roll(seen % window, 2)
        layer.values = layer.values.roll(seen % window, 2)
    monkeypatch.setattr(vision._generic_decode_graphs, "_SLOT_RING_LAYERS", (type(ring[0]),))
    for a, b in zip(vision._continue_generated_cache(model, cache).layers, want):
        assert torch.equal(a.keys, b.keys) and torch.equal(a.values, b.values)
