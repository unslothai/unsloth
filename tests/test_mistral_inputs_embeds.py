# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import sys
import types

import pytest
import torch
import torch.nn.functional as F
from transformers import MistralConfig, MistralForCausalLM
from transformers.modeling_outputs import BaseModelOutputWithPast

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


def _tiny_mistral():
    cfg = MistralConfig(
        vocab_size = 64,
        hidden_size = 32,
        intermediate_size = 64,
        num_hidden_layers = 2,
        num_attention_heads = 4,
        num_key_value_heads = 2,
        sliding_window = 8,
    )
    model = MistralForCausalLM(cfg).eval()
    model.max_seq_length = 128
    rotary = _CpuRotaryEmbedding(dim = 8, max_position_embeddings = 128)
    for layer in model.model.layers:
        layer._per_layer_device = torch.device("cpu")
        layer.self_attn.rotary_emb = rotary
    return model


def test_mistral_inputs_embeds_matches_input_ids_across_sliding_window():
    model = _tiny_mistral()
    ids = torch.tensor(
        [
            [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
            [0, 0, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
        ]
    )
    mask = torch.tensor([[1] * 12, [0, 0] + [1] * 10], dtype = torch.long)
    embeds = model.model.embed_tokens(ids)

    with torch.no_grad():
        ref = M.MistralForCausalLM_fast_forward(model, input_ids = ids)
        got = M.MistralForCausalLM_fast_forward(model, inputs_embeds = embeds)
        ref_masked = M.MistralForCausalLM_fast_forward(model, input_ids = ids, attention_mask = mask)
        got_masked = M.MistralForCausalLM_fast_forward(
            model, inputs_embeds = embeds, attention_mask = mask
        )

    assert torch.allclose(got.logits, ref.logits, atol = 1e-6)
    assert torch.allclose(got_masked.logits, ref_masked.logits, atol = 1e-6)


def test_mistral_inputs_embeds_training_loss_and_grads(monkeypatch):
    def _torch_ce(
        logits,
        labels,
        n_items = None,
        logit_softcapping = 0,
        logit_scaling = 0,
    ):
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()
        return F.cross_entropy(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))

    monkeypatch.setenv("UNSLOTH_RETURN_LOGITS", "1")
    monkeypatch.setattr(M, "fast_cross_entropy_loss", _torch_ce)
    model = _tiny_mistral().train()
    ids = torch.tensor([[1, 2, 3, 4, 5, 6]])
    labels = ids.clone()
    embeds = model.model.embed_tokens(ids).detach().requires_grad_(True)

    ref = M.MistralForCausalLM_fast_forward(model, input_ids = ids, labels = labels)
    got = M.MistralForCausalLM_fast_forward(model, inputs_embeds = embeds, labels = labels)
    assert torch.allclose(got.loss, ref.loss, atol = 1e-6)
    got.loss.backward()
    assert embeds.grad is not None and embeds.grad.abs().sum() > 0


def test_mistral_generate_with_inputs_embeds(monkeypatch):
    monkeypatch.setattr(L, "DEVICE_TYPE_TORCH", "cpu")
    monkeypatch.setattr(L, "DEVICE_COUNT", 1)
    model = _tiny_mistral()
    model.forward = types.MethodType(M.MistralForCausalLM_fast_forward, model)
    model.prepare_inputs_for_generation = types.MethodType(
        L._fast_prepare_inputs_for_generation, model
    )
    ids = torch.tensor([[1, 2, 3, 4]])
    embeds = model.model.embed_tokens(ids)

    with torch.no_grad():
        from_ids = model.generate(input_ids = ids, max_new_tokens = 2, do_sample = False)
        from_embeds = model.generate(inputs_embeds = embeds, max_new_tokens = 2, do_sample = False)

    assert torch.equal(from_embeds[:, -2:], from_ids[:, -2:])


def test_mistral_inputs_embeds_xformers_mask_branch(monkeypatch):
    seen = []

    class _LowerTriangular:
        pass

    class _BlockDiag:
        def __init__(self, seqlens):
            self.seqlens = seqlens

        def make_local_attention(self, window_size):
            seen.append((self.seqlens, window_size))
            return self

    block_cls = type(
        "BlockDiagonalCausalMask",
        (),
        {"from_seqlens": staticmethod(lambda seqlens: _BlockDiag(seqlens))},
    )
    fake_xformers = types.SimpleNamespace(
        attn_bias = types.SimpleNamespace(
            LowerTriangularMask = _LowerTriangular,
            BlockDiagonalCausalMask = block_cls,
        )
    )
    monkeypatch.setattr(M, "HAS_XFORMERS", True)
    monkeypatch.setattr(M, "xformers", fake_xformers, raising = False)
    monkeypatch.setitem(sys.modules, "xformers", fake_xformers)

    captured_masks = []

    def _stub_backbone(self, **kwargs):
        captured_masks.append(kwargs["causal_mask"])
        bsz, q_len = kwargs["inputs_embeds"].shape[:2]
        return BaseModelOutputWithPast(last_hidden_state = torch.zeros(bsz, q_len, 32))

    monkeypatch.setattr(M, "_run_backbone", _stub_backbone)
    model = _tiny_mistral()
    with torch.no_grad():
        M.MistralForCausalLM_fast_forward(model, inputs_embeds = torch.zeros(2, 10, 32))
    assert seen == [([10, 10], 8)]
    assert isinstance(captured_masks[0], _BlockDiag)


def test_mistral_inputs_embeds_validation_continuation_and_logits_to_keep():
    model = _tiny_mistral()
    ids = torch.tensor([[1, 2, 3, 4]])
    embeds = model.model.embed_tokens(ids)

    with torch.no_grad():
        prefill = M.MistralForCausalLM_fast_forward(model, inputs_embeds = embeds, use_cache = True)
        past = prefill.past_key_values

        for kwargs in (
            {},
            {"past_key_values": past},
            {"input_ids": ids[:, :1], "inputs_embeds": embeds[:, :1]},
            {"input_ids": ids[:, :1], "inputs_embeds": embeds[:, :1], "past_key_values": past},
        ):
            with pytest.raises(ValueError):
                M.MistralForCausalLM_fast_forward(model, **kwargs)

        keep_ref = M.MistralForCausalLM_fast_forward(model, input_ids = ids, logits_to_keep = 1)
        keep_got = M.MistralForCausalLM_fast_forward(model, inputs_embeds = embeds, logits_to_keep = 1)
        assert keep_got.logits.shape == (1, 1, 64)
        assert torch.allclose(keep_got.logits, keep_ref.logits, atol = 1e-6)


def test_mistral_inputs_embeds_with_past_forwards_cached_prefill_defaults(monkeypatch):
    seen = []

    def _stub_backbone(self, **kwargs):
        seen.append((kwargs["position_ids"], kwargs["attention_mask"], kwargs["inputs_embeds"]))
        bsz, q_len = kwargs["inputs_embeds"].shape[:2]
        return BaseModelOutputWithPast(last_hidden_state = torch.zeros(bsz, q_len, 32))

    monkeypatch.setattr(M, "_run_backbone", _stub_backbone)
    model = _tiny_mistral()
    past = tuple((torch.zeros(1, 2, 4, 8), torch.zeros(1, 2, 4, 8)) for _ in range(2))
    next_embeds = torch.zeros(1, 2, 32)

    with torch.no_grad():
        out = M.MistralForCausalLM_fast_forward(
            model, inputs_embeds = next_embeds, past_key_values = past
        )
    assert out.logits.shape == (1, 2, 64)
    assert torch.equal(seen[0][0], torch.tensor([[4, 5]]))
    assert torch.equal(seen[0][1], torch.ones((1, 6), dtype = torch.long))
    assert seen[0][2] is next_embeds
