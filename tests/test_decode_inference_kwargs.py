# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import inspect

import torch
from transformers import CohereConfig, CohereForCausalLM

import unsloth.models.cohere as C
import unsloth.models.falcon_h1 as F
import unsloth.models.gemma as G
import unsloth.models.gemma2 as G2
import unsloth.models.granite as Gr
import unsloth.models.llama as L


def test_all_causal_lm_inference_backends_accept_var_kwargs():
    backends = [
        L.LlamaModel_fast_forward_inference,
        G.GemmaModel_fast_forward_inference,
        G2.Gemma2Model_fast_forward_inference,
        Gr.GraniteModel_fast_forward_inference,
        C.CohereModel_fast_forward_inference,
        F._FalconH1_fast_forward_inference(),
    ]
    for fn in backends:
        params = inspect.signature(fn).parameters.values()
        assert any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params), fn.__qualname__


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


def test_cohere_decode_accepts_prepare_inputs_and_transformers_kwargs(monkeypatch):
    monkeypatch.setattr(L, "DEVICE_TYPE_TORCH", "cpu")
    monkeypatch.setattr(C, "DEVICE_COUNT", 1)
    monkeypatch.setattr(L, "DEVICE_COUNT", 1)
    cfg = CohereConfig(
        vocab_size = 64,
        hidden_size = 32,
        intermediate_size = 64,
        num_hidden_layers = 2,
        num_attention_heads = 4,
        num_key_value_heads = 2,
    )
    model = CohereForCausalLM(cfg).eval()
    model.max_seq_length = 128
    rotary = _CpuRotaryEmbedding(dim = 8, max_position_embeddings = 128)
    for layer in model.model.layers:
        layer._per_layer_device = torch.device("cpu")
        layer.self_attn.rotary_emb = rotary

    fwd = L.CausalLM_fast_forward(C.CohereModel_fast_forward_inference)
    past = tuple((torch.zeros(1, 2, 3, 8), torch.zeros(1, 2, 3, 8)) for _ in range(2))
    prepared = L._fast_prepare_inputs_for_generation(
        model,
        input_ids = torch.tensor([[1, 2, 3, 4]]),
        past_key_values = past,
        attention_mask = torch.ones((1, 4), dtype = torch.long),
    )
    with torch.no_grad():
        out = fwd(model, return_dict = True, next_sequence_length = 5, **prepared)
    assert out.logits.shape == (1, 1, 64)
    assert out.past_key_values[0][0].shape[-2] == 4


def test_falcon_h1_decode_ignores_extra_generation_kwargs():
    called = []

    def stub_attn(layer, *args, **kwargs):
        called.append("attn")
        return torch.zeros(1, 1, 16), (torch.zeros(1, 2, 4, 8), torch.zeros(1, 2, 4, 8))

    def stub_mlp(
        layer,
        X,
        temp_gate,
        temp_up,
        gate_multiplier = 1.0,
        down_multiplier = 1.0,
    ):
        called.append("mlp")
        return torch.zeros_like(X)

    class _Norm(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(16))
            self.variance_epsilon = 1e-5

        def forward(self, x):
            return x

    class _Layer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.input_layernorm = _Norm()
            self.pre_ff_layernorm = _Norm()
            self.self_attn = torch.nn.Module()
            self.feed_forward = torch.nn.Module()
            self.attention_in_multiplier = 1.0
            self.attn_out_multiplier = 1.0
            self.ssm_out_multiplier = 1.0
            self._per_layer_device = torch.device("cpu")

        def mamba(self, hidden_states, **kwargs):
            return torch.zeros_like(hidden_states)

        def forward(self, *args, **kwargs):
            raise AssertionError("should use fast inference path")

    class _Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embed_tokens = torch.nn.Embedding(32, 16)
            self.layers = torch.nn.ModuleList([_Layer()])
            self.final_layernorm = _Norm()

    class _StubFalconH1(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = type(
                "Cfg",
                (),
                {
                    "hidden_size": 16,
                    "intermediate_size": 32,
                    "mlp_multipliers": (1.0, 1.0),
                    "embedding_multiplier": 1.0,
                    "torch_dtype": torch.float32,
                    "dtype": torch.float32,
                    "use_return_dict": True,
                },
            )()
            self.max_seq_length = 64
            self.model = _Model()
            self.lm_head = torch.nn.Linear(16, 32, bias = False)

    decode_fn = F._FalconH1_fast_forward_inference(
        attention_fast_forward_inference = stub_attn,
        mlp_fast_forward_inference = stub_mlp,
    )
    model = _StubFalconH1().eval()
    past = ((torch.zeros(1, 2, 3, 8), torch.zeros(1, 2, 3, 8)),)
    with torch.no_grad():
        out = decode_fn(
            model,
            input_ids = torch.tensor([[4]]),
            past_key_values = past,
            position_ids = torch.tensor([[3]]),
            cache_position = torch.tensor([3]),
            next_sequence_length = 4,
        )
    assert out.last_hidden_state.shape == (1, 1, 16)
    assert out.past_key_values[0][0].shape[-2] == 4
    assert called == ["attn", "mlp"]
