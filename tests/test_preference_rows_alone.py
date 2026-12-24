# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Preference trainers run each row of a batch alone and unpadded: same hidden states and gradients as the padded
batch, one row's activations at a time. Llama packs its rows without this; Qwen3.5 stayed padded."""

import types

import pytest
import torch

import test_varlen_pack as packed

vp, dps = packed.vp, packed.dps
LENGTHS, WIDTH = [11, 5, 9, 14], 14


def _llama():
    from transformers import LlamaConfig, LlamaForCausalLM
    return LlamaForCausalLM(
        LlamaConfig(
            vocab_size = 64,
            hidden_size = 32,
            intermediate_size = 48,
            num_hidden_layers = 2,
            num_attention_heads = 4,
            num_key_value_heads = 2,
            max_position_embeddings = 64,
            attn_implementation = "eager",
        )
    )


def _multimodal():
    """A wrapper whose decoder sits one level deeper, as in Qwen3.5 and Gemma 4; it wants token types."""
    llama = _llama()

    class Wrapper(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.language_model = llama.model

        def forward(
            self,
            input_ids,
            attention_mask = None,
            token_type_ids = None,
            **kwargs,
        ):
            assert token_type_ids is None or token_type_ids.shape == input_ids.shape
            return self.language_model(input_ids = input_ids, attention_mask = attention_mask, **kwargs)

    class Causal(torch.nn.Module):
        base_model_prefix = "model"

        def __init__(self):
            super().__init__()
            self.model, self.lm_head, self.config = Wrapper(), llama.lm_head, llama.config

        def get_input_embeddings(self):
            return llama.get_input_embeddings()

    return Causal()


@pytest.fixture(autouse = True)
def _on_a_card(monkeypatch):
    monkeypatch.setattr(dps, "_decoder_device", lambda model: types.SimpleNamespace(type = "cuda"))
    monkeypatch.setenv("UNSLOTH_DPO_PREFIX_SHARE", "0")
    monkeypatch.setenv("UNSLOTH_VARLEN_PACKING", "0")
    monkeypatch.setenv("UNSLOTH_PREFERENCE_ROWS_ALONE", "4")
    torch.manual_seed(0)


def _run(model, ids, mask, alone, **kwargs):
    seen = []
    decoder = model.model if hasattr(model.model, "layers") else model.model.language_model
    hook = decoder.layers[0].register_forward_pre_hook(
        lambda m, args, kw: seen.append(tuple(args[0].shape[:2])), with_kwargs = True
    )
    model.zero_grad()
    trainer = types.SimpleNamespace(model = model)
    try:
        if alone:
            with dps.preference_prefix_share(trainer, model):
                hidden = model.model(input_ids = ids, attention_mask = mask, **kwargs)[0]
        else:
            hidden = model.model(input_ids = ids, attention_mask = mask, **kwargs)[0]
    finally:
        hook.remove()
    logps = model.lm_head(hidden)[:, :-1].log_softmax(-1).gather(-1, ids[:, 1:, None])[..., 0]
    logps = (logps * mask[:, 1:] * mask[:, :-1]).sum(
        -1
    )  # a row's first token has nothing before it
    chosen, rejected = logps.chunk(2)
    loss = -torch.nn.functional.logsigmoid(chosen - rejected).mean()
    loss.backward()
    return logps.detach(), {n: p.grad.clone() for n, p in model.named_parameters()}, seen


@pytest.mark.parametrize("build", [_llama, _multimodal])
@pytest.mark.parametrize("left", [False, True])
def test_rows_alone_equal_the_padded_batch(build, left):
    model = build().double()
    ids, mask = packed._batch(LENGTHS, WIDTH, left)
    # Left padded rows need their own positions; alone they start at 0.
    want_kwargs = {"position_ids": (mask.cumsum(-1) - 1).clamp(min = 0)} if left else {}
    extra = {"token_type_ids": torch.zeros_like(ids)} if build is _multimodal else {}
    want, want_grads, padded = _run(model, ids, mask, False, **want_kwargs, **extra)
    count = vp.ALONE_COUNT
    got, got_grads, alone = _run(model, ids, mask, True, **extra)
    assert vp.ALONE_COUNT == count + 1
    assert padded == [(4, WIDTH)] and alone == [(1, n) for n in LENGTHS]
    torch.testing.assert_close(got, want, rtol = 1e-9, atol = 1e-9)
    for name, grad in want_grads.items():
        torch.testing.assert_close(got_grads[name], grad, rtol = 1e-8, atol = 1e-9)


def test_short_rows_and_gaps_keep_the_old_path(monkeypatch):
    model = _llama()
    ids, mask = packed._batch(LENGTHS, WIDTH)
    monkeypatch.setenv("UNSLOTH_PREFERENCE_ROWS_ALONE", "6")
    assert _run(model, ids, mask, True)[2] == [(4, WIDTH)]
    monkeypatch.setenv("UNSLOTH_PREFERENCE_ROWS_ALONE", "0")
    assert _run(model, ids, mask, True)[2] == [(4, WIDTH)]
    mask[0, 3] = 0
    assert vp.build_rows_layout(ids, mask, 1) is None


def test_the_length_dependent_rope_keeps_the_padded_batch():
    model = _llama()
    model.config.rope_scaling = {"rope_type": "dynamic", "factor": 2.0}
    ids, mask = packed._batch(LENGTHS, WIDTH)
    assert _run(model, ids, mask, True)[2] == [(4, WIDTH)]
