# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Unsloth's one-token decode step cut between pipeline stages: a stage before the last hands on the residual stream,
the next one starts from it in place of an embedding. Same bits as the uncut step."""

import types

import pytest
import torch

from unsloth.models import llama as llama_module

HIDDEN, HEADS, LAYERS, ROWS, PAST = 32, 4, 4, 3, 5


def _model(dtype):
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(0)
    config = LlamaConfig(
        hidden_size = HIDDEN,
        intermediate_size = 64,
        num_hidden_layers = LAYERS,
        num_attention_heads = HEADS,
        num_key_value_heads = 2,
        vocab_size = 64,
        max_position_embeddings = 128,
    )
    config.torch_dtype = dtype
    return LlamaForCausalLM(config).to(dtype)


def _attention(
    self,
    hidden_states,
    past_key_value,
    position_ids,
    do_prefill = False,
    attention_mask = None,
    rotary_seq_len = None,
):
    """Stands in for the GPU attention: depends on the layer's weights, its cache and the positions."""
    keys, values = past_key_value
    out = self.o_proj(self.q_proj(hidden_states)) + keys.mean() * position_ids[..., None]
    grown = torch.cat([keys, keys[:, :, -1:]], dim = 2)
    return out.to(hidden_states.dtype), (grown, values)


def _mlp(
    self,
    X,
    temp_gate = None,
    temp_up = None,
    **kwargs,
):
    return self(X)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("cut", [1, 2, 3])
def test_a_decode_step_cut_between_stages_matches_the_whole_step(cut, dtype, monkeypatch):
    monkeypatch.setattr(llama_module, "onload_offloaded", lambda layer: None)
    monkeypatch.setattr(llama_module, "release_offloaded", lambda onloaded: None)
    monkeypatch.setattr(llama_module, "per_layer_device", lambda layer: (torch.device("cpu"), 0))
    monkeypatch.setattr(llama_module, "DEVICE_COUNT", 1)
    model = _model(dtype)
    step = llama_module._LlamaModel_fast_forward_inference(_attention, _mlp)
    past = [
        tuple(torch.randn(ROWS, 2, PAST, HIDDEN // HEADS, dtype = dtype) for _ in range(2))
        for _ in range(LAYERS)
    ]
    ids = torch.tensor([[3], [7], [11]])
    positions = torch.full((ROWS, 1), PAST)
    decoder = model.model

    def view(embed, layers, norm):
        body = types.SimpleNamespace(
            embed_tokens = embed, layers = list(layers), norm = norm, rotary_emb = None
        )
        return types.SimpleNamespace(config = model.config, max_seq_length = 128, model = body)

    with torch.no_grad():
        whole = step(view(decoder.embed_tokens, decoder.layers, decoder.norm), ids, past, positions)
        first = step(
            view(decoder.embed_tokens, decoder.layers[:cut], None), ids, past[:cut], positions
        )
        assert first.last_hidden_state.dtype == dtype
        last = step(
            view(lambda _: first.last_hidden_state.clone(), decoder.layers[cut:], decoder.norm),
            ids,
            past[cut:],
            positions,
        )
    assert torch.equal(last.last_hidden_state, whole.last_hidden_state)
    cache = [*first.past_key_values, *last.past_key_values]
    assert len(cache) == LAYERS and all(
        torch.equal(a[0], b[0]) for a, b in zip(cache, whole.past_key_values)
    )
