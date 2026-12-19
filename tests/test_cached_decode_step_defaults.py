# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Reusing a KV cache on the fast forwards as on transformers: a manual decode step,
model(input_ids = next_token, past_key_values = cache), continues after the cache and returns a model
output, and generate() accepts a cache the caller passes in. CPU checks on stubbed decoders."""

from types import SimpleNamespace

import pytest
import torch
from transformers.modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast

import unsloth.models.llama as llama_module
import unsloth.models.mistral as mistral_module

VOCAB, HIDDEN, BSZ, PAST = 16, 8, 2, 5
FORWARDS = ["llama", "mistral"]


def _cache(layers = 2):
    return tuple(
        (torch.randn(BSZ, 1, PAST, 4), torch.randn(BSZ, 1, PAST, 4)) for _ in range(layers)
    )


def _forward(module_name, decoder = None):
    if module_name == "llama":
        return llama_module.CausalLM_fast_forward(decoder)
    return mistral_module.MistralForCausalLM_fast_forward


def _step(monkeypatch, module_name, **kwargs):
    """One cached single-token forward on a stub: (output, what the decoder was called with)."""
    # The eager step on every device: the CUDA graph replay returns None without positions.
    monkeypatch.setattr(llama_module._decode_graphs, "enabled", lambda: False)
    monkeypatch.delenv("UNSLOTH_RETURN_HIDDEN_STATES", raising = False)
    torch.manual_seed(0)
    hidden = torch.randn(BSZ, 1, HIDDEN)
    seen = {}

    def decoder(self, input_ids, past_key_values, **decoder_kwargs):
        seen.update(decoder_kwargs, past_key_values = past_key_values)
        return BaseModelOutputWithPast(last_hidden_state = hidden, past_key_values = past_key_values)

    # Mistral's forward calls the Llama decode step by its module-level name.
    monkeypatch.setattr(mistral_module, "LlamaModel_fast_forward_inference", decoder)
    config = SimpleNamespace(
        output_attentions = False,
        output_hidden_states = False,
        use_return_dict = True,
        model_type = module_name,
        final_logit_softcapping = 0,
        logit_scale = 0,
        torch_dtype = torch.float32,
        sliding_window = None,
    )
    stub = SimpleNamespace(
        model = SimpleNamespace(),
        lm_head = torch.nn.Linear(HIDDEN, VOCAB, bias = False),
        training = False,
        config = config,
    )
    with torch.no_grad():
        output = _forward(module_name, decoder)(
            stub, input_ids = torch.zeros(BSZ, 1, dtype = torch.long), **kwargs
        )
    return output, seen


@pytest.mark.parametrize("module_name", FORWARDS)
def test_decode_step_without_position_ids_continues_after_the_cache(monkeypatch, module_name):
    # main: AttributeError: 'NoneType' object has no attribute 'max' in the decode path.
    cache = _cache()
    _, seen = _step(monkeypatch, module_name, past_key_values = cache)
    assert seen["position_ids"].tolist() == [[PAST]] * BSZ
    assert seen["position_ids"].dtype == torch.long
    assert seen["past_key_values"] is cache


@pytest.mark.parametrize("module_name", FORWARDS)
def test_decode_step_keeps_the_position_ids_generate_passes(monkeypatch, module_name):
    position_ids = torch.full((BSZ, 1), 9)
    _, seen = _step(monkeypatch, module_name, past_key_values = _cache(), position_ids = position_ids)
    assert seen["position_ids"] is position_ids


@pytest.mark.parametrize("module_name", FORWARDS)
def test_decode_step_returns_a_model_output_unless_asked_for_a_tuple(monkeypatch, module_name):
    # main, Llama forward: a bare tuple, so `.logits` / `.past_key_values` of the step fail.
    output, _ = _step(monkeypatch, module_name, past_key_values = _cache())
    assert isinstance(output, CausalLMOutputWithPast)
    assert output.logits.shape == (BSZ, 1, VOCAB)
    as_tuple, _ = _step(monkeypatch, module_name, past_key_values = _cache(), return_dict = False)
    assert isinstance(as_tuple, tuple)
    torch.testing.assert_close(as_tuple[0], output.logits)


@pytest.mark.parametrize("module_name", FORWARDS)
def test_decode_step_reads_the_cache_keyword(monkeypatch, module_name):
    # transformers 5.24 spells past_key_values `cache`; a non-None `cache` wins as before.
    cache = _cache()
    output, seen = _step(monkeypatch, module_name, cache = cache)
    assert seen["past_key_values"] is cache
    assert seen["position_ids"].tolist() == [[PAST]] * BSZ
    assert "cache" not in seen
    assert isinstance(output, CausalLMOutputWithPast)
    _, seen = _step(monkeypatch, module_name, cache = cache, past_key_values = _cache())
    assert seen["past_key_values"] is cache


@pytest.mark.parametrize("module_name", FORWARDS)
def test_generate_accepts_a_caller_cache(module_name):
    # generate(..., past_key_values = prompt_cache) reaches transformers' model-kwargs check as
    # `cache` on 5.24+, which reads the forward's signature. main: "The following `model_kwargs`
    # are not used by the model: ['cache']".
    from transformers import LlamaConfig, LlamaForCausalLM

    class FastForwardModel(LlamaForCausalLM):
        forward = _forward(module_name, llama_module.LlamaModel_fast_forward_inference)
        prepare_inputs_for_generation = llama_module._fast_prepare_inputs_for_generation

    config = LlamaConfig(
        num_hidden_layers = 1,
        hidden_size = 16,
        intermediate_size = 32,
        num_attention_heads = 2,
        num_key_value_heads = 1,
        vocab_size = VOCAB,
    )
    model = FastForwardModel(config)
    model._validate_model_kwargs({"cache": _cache(), "attention_mask": torch.ones(BSZ, PAST + 1)})
    with pytest.raises(ValueError, match = "not_a_forward_argument"):
        model._validate_model_kwargs({"not_a_forward_argument": 1})
