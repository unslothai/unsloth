# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import torch
from transformers import LlamaConfig, LlamaForCausalLM, MistralConfig, MistralForCausalLM
from transformers.modeling_outputs import CausalLMOutputWithPast

import unsloth.models._decode_graphs as G
import unsloth.models.llama as L
import unsloth.models.mistral as M


class _CpuRotaryEmbedding(torch.nn.Module):
    def __init__(
        self,
        dim = 8,
        max_position_embeddings = 128,
        base = 10000.0,
    ):
        super().__init__()
        self.dim = dim
        self.max_position_embeddings = max_position_embeddings
        self.max_seq_length = max_position_embeddings
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype = torch.float32) / dim))
        t = torch.arange(max_position_embeddings, dtype = torch.float32)
        freqs = torch.outer(t, inv_freq)
        emb = torch.cat((freqs, freqs), dim = -1)
        self.cos_cached = emb.cos()
        self.sin_cached = emb.sin()

    def get_cached(
        self,
        seq_len,
        device_index = 0,
    ):
        return self.cos_cached[:seq_len], self.sin_cached[:seq_len]

    def extend_rope_embedding(self, x, seq_len):
        return self.cos_cached, self.sin_cached


def _cpu_llama(return_dict = True):
    cfg = LlamaConfig(
        vocab_size = 64,
        hidden_size = 32,
        intermediate_size = 64,
        num_hidden_layers = 2,
        num_attention_heads = 4,
        num_key_value_heads = 2,
        return_dict = return_dict,
    )
    model = LlamaForCausalLM(cfg).eval()
    model.max_seq_length = 128
    rotary = _CpuRotaryEmbedding(dim = 8, max_position_embeddings = 128)
    for layer in model.model.layers:
        layer._per_layer_device = torch.device("cpu")
        layer.self_attn.rotary_emb = rotary
    return model


def _cpu_mistral():
    cfg = MistralConfig(
        vocab_size = 64,
        hidden_size = 32,
        intermediate_size = 64,
        num_hidden_layers = 2,
        num_attention_heads = 4,
        num_key_value_heads = 2,
        sliding_window = 16,
    )
    model = MistralForCausalLM(cfg).eval()
    model.max_seq_length = 128
    rotary = _CpuRotaryEmbedding(dim = 8, max_position_embeddings = 128)
    for layer in model.model.layers:
        layer._per_layer_device = torch.device("cpu")
        layer.self_attn.rotary_emb = rotary
    return model


def _past(bsz = 1, past_len = 4):
    gen = torch.Generator(device = "cpu").manual_seed(0)
    return tuple(
        (
            torch.randn(bsz, 2, past_len, 8, generator = gen),
            torch.randn(bsz, 2, past_len, 8, generator = gen),
        )
        for _ in range(2)
    )


def _enable_graph_spy(monkeypatch):
    monkeypatch.setattr(G, "ENABLED", None)
    monkeypatch.delenv("UNSLOTH_DECODE_CUDA_GRAPHS", raising = False)
    monkeypatch.setattr(G, "_DEFAULT_OK", True)
    monkeypatch.setattr(G, "_STUDIO_DEFAULT_OK", True)
    calls = []

    def decode_step(
        model,
        fast_forward_inference,
        logits_fn,
        mask_fn,
        input_ids,
        past,
        position_ids = None,
        *rest,
    ):
        calls.append((fast_forward_inference, position_ids))
        logits = torch.full((input_ids.shape[0], 1, model.config.vocab_size), 3.0)
        return logits, past

    monkeypatch.setattr(G, "decode_step", decode_step)
    return calls


def test_decode_resolves_return_dict_default_on_eager_and_graphed_paths(monkeypatch):
    monkeypatch.setattr(L, "DEVICE_TYPE_TORCH", "cpu")
    monkeypatch.setattr(L, "DEVICE_COUNT", 1)
    fwd = L.CausalLM_fast_forward(L.LlamaModel_fast_forward_inference)
    tok = torch.tensor([[5]])
    pos = torch.tensor([[4]])

    model = _cpu_llama(return_dict = True)
    with torch.no_grad():
        out = fwd(model, input_ids = tok, past_key_values = _past(), position_ids = pos)
    assert isinstance(out, CausalLMOutputWithPast)
    assert out.logits.shape == (1, 1, 64)

    with torch.no_grad():
        tup = fwd(
            model,
            input_ids = tok,
            past_key_values = _past(),
            position_ids = pos,
            return_dict = False,
        )
    assert isinstance(tup, tuple)

    model_tuple = _cpu_llama(return_dict = False)
    with torch.no_grad():
        tup_cfg = fwd(model_tuple, input_ids = tok, past_key_values = _past(), position_ids = pos)
    assert isinstance(tup_cfg, tuple)

    calls = _enable_graph_spy(monkeypatch)
    with G.generate_scope(), torch.no_grad():
        g_out = fwd(model, input_ids = tok, past_key_values = _past(), position_ids = pos)
        g_tup = fwd(model_tuple, input_ids = tok, past_key_values = _past(), position_ids = pos)
    assert len(calls) == 2
    assert isinstance(g_out, CausalLMOutputWithPast)
    assert isinstance(g_tup, tuple)


def test_decode_defaults_position_ids_unmasked_and_left_padded(monkeypatch):
    monkeypatch.setattr(L, "DEVICE_TYPE_TORCH", "cpu")
    monkeypatch.setattr(L, "DEVICE_COUNT", 1)
    fwd = L.CausalLM_fast_forward(L.LlamaModel_fast_forward_inference)

    for make_model, call in (
        (_cpu_llama, fwd),
        (_cpu_mistral, M.MistralForCausalLM_fast_forward),
    ):
        model = make_model()
        tok = torch.tensor([[7]])
        with torch.no_grad():
            defaulted = call(model, input_ids = tok, past_key_values = _past(1, 4))
            explicit = call(
                model,
                input_ids = tok,
                past_key_values = _past(1, 4),
                position_ids = torch.tensor([[4]]),
            )
        assert torch.allclose(defaulted.logits, explicit.logits, atol = 1e-6)

        model_b = make_model()
        prompt = torch.tensor([[0, 0, 3, 4], [1, 2, 3, 4]])
        prefill_mask = torch.tensor([[0, 0, 1, 1], [1, 1, 1, 1]], dtype = torch.long)
        tok_b = torch.tensor([[7], [9]])
        decode_mask = torch.tensor([[0, 0, 1, 1, 1], [1, 1, 1, 1, 1]], dtype = torch.long)
        with torch.no_grad():
            full = model_b(
                input_ids = torch.cat((prompt, tok_b), dim = 1),
                attention_mask = decode_mask,
                use_cache = False,
            )
            hf_prefill = model_b(
                input_ids = prompt,
                attention_mask = prefill_mask,
                use_cache = True,
            )
            hf_decode = model_b(
                input_ids = tok_b,
                past_key_values = hf_prefill.past_key_values,
                attention_mask = decode_mask,
                use_cache = True,
            )
            fast_prefill = call(
                model_b,
                input_ids = prompt,
                attention_mask = prefill_mask,
                use_cache = True,
            )
            fast_decode = call(
                model_b,
                input_ids = tok_b,
                past_key_values = fast_prefill.past_key_values,
                attention_mask = decode_mask,
                use_cache = True,
            )
            explicit_b = call(
                model_b,
                input_ids = tok_b,
                past_key_values = fast_prefill.past_key_values,
                attention_mask = decode_mask,
                position_ids = torch.tensor([[4], [4]]),
                use_cache = True,
            )
        torch.testing.assert_close(fast_decode.logits, full.logits[:, -1:, :], atol = 1e-5, rtol = 1e-5)
        assert torch.allclose(fast_decode.logits, hf_decode.logits, atol = 1e-5)
        assert torch.allclose(fast_decode.logits, explicit_b.logits, atol = 1e-6)


def test_graphed_decode_bypasses_tensor_logits_to_keep(monkeypatch):
    monkeypatch.setattr(L, "DEVICE_TYPE_TORCH", "cpu")
    monkeypatch.setattr(L, "DEVICE_COUNT", 1)
    calls = _enable_graph_spy(monkeypatch)
    fwd = L.CausalLM_fast_forward(L.LlamaModel_fast_forward_inference)
    model = _cpu_llama()
    tok = torch.tensor([[5]])
    pos = torch.tensor([[4]])

    with G.generate_scope(), torch.no_grad():
        empty_keep = fwd(
            model,
            input_ids = tok,
            past_key_values = _past(),
            position_ids = pos,
            logits_to_keep = torch.tensor([], dtype = torch.long),
        )
        num_keep = fwd(
            model,
            input_ids = tok,
            past_key_values = _past(),
            position_ids = pos,
            num_logits_to_keep = torch.tensor([0], dtype = torch.long),
        )
    assert calls == []
    assert empty_keep.logits.shape == (1, 0, 64)
    assert num_keep.logits.shape == (1, 1, 64)


def test_graphed_decode_defaults_position_ids_for_llama_and_mistral(monkeypatch):
    monkeypatch.setattr(L, "DEVICE_TYPE_TORCH", "cpu")
    monkeypatch.setattr(L, "DEVICE_COUNT", 1)
    calls = _enable_graph_spy(monkeypatch)
    fwd = L.CausalLM_fast_forward(L.LlamaModel_fast_forward_inference)
    llama = _cpu_llama()
    mistral = _cpu_mistral()
    mask = torch.tensor([[0, 0, 1, 1, 1], [1, 1, 1, 1, 1]], dtype = torch.long)

    with G.generate_scope(), torch.no_grad():
        fwd(llama, input_ids = torch.tensor([[5]]), past_key_values = _past(1, 4))
        M.MistralForCausalLM_fast_forward(
            mistral, input_ids = torch.tensor([[5]]), past_key_values = _past(1, 4)
        )
        M.MistralForCausalLM_fast_forward(
            mistral,
            input_ids = torch.tensor([[5], [7]]),
            past_key_values = _past(2, 4),
            attention_mask = mask,
        )

    assert len(calls) == 3
    assert torch.equal(calls[0][1], torch.tensor([[4]]))
    assert calls[0][1]._unsloth_position_bound == 5
    assert torch.equal(calls[1][1], torch.tensor([[4]]))
    assert calls[1][1]._unsloth_position_bound == 5
    assert torch.equal(calls[2][1], torch.tensor([[4], [4]]))
    assert calls[2][1]._unsloth_position_bound == 5
