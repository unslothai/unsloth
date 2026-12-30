# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Fast Gemma 2 training uses the attention_dropout the caller passes, on the mask Transformers draws."""

from types import SimpleNamespace

import pytest
import torch

import unsloth  # noqa: F401
import unsloth.kernels.flex_attention as flex_module
import unsloth.models.gemma2 as gemma2_module
import unsloth.utils.attention_dispatch as ad
from transformers import Gemma2Config
from transformers.models.gemma2.modeling_gemma2 import (
    Gemma2Attention,
    Gemma2DecoderLayer,
    Gemma2RotaryEmbedding,
)
from unsloth.models.gemma2 import Gemma2Attention_fast_forward

TOKENS = 8


def _rope(
    Q,
    K,
    cos,
    sin,
    position_ids = None,
):
    from transformers.models.gemma2.modeling_gemma2 import apply_rotary_pos_emb
    return apply_rotary_pos_emb(Q, K, cos, sin)


@pytest.fixture
def attention(monkeypatch):
    monkeypatch.setattr(gemma2_module, "fast_rope_embedding", _rope)
    monkeypatch.setitem(flex_module._SOFTCAP_EAGER, "cpu", True)

    def build(dropout):
        torch.manual_seed(0)
        config = Gemma2Config(
            hidden_size = 32,
            num_attention_heads = 4,
            num_key_value_heads = 2,
            head_dim = 8,
            query_pre_attn_scalar = 8,
            num_hidden_layers = 2,
            vocab_size = 32,
            attention_dropout = dropout,
        )
        config._attn_implementation = "eager"
        attn = Gemma2Attention(config, layer_idx = 1).train()
        attn.num_key_value_groups = 2
        x = torch.randn(2, TOKENS, 32)
        positions = torch.arange(TOKENS)[None].expand(2, -1)
        tables = Gemma2RotaryEmbedding(config)(x, positions)
        attn.rotary_emb = SimpleNamespace(get_cached = lambda *a: tables)
        return attn, x, tables

    return build


MASK = torch.triu(torch.full((TOKENS, TOKENS), -torch.inf), diagonal = 1)


@pytest.mark.parametrize("training", [True, False])
def test_softcapping_attention_equals_transformers(attention, training):
    attn, x, tables = attention(0.25)
    attn.train(training)
    torch.manual_seed(1)
    want = attn(hidden_states = x, position_embeddings = tables, attention_mask = MASK[None, None])[0]
    torch.manual_seed(1)
    got = Gemma2Attention_fast_forward(attn, x, causal_mask = MASK)[0]
    torch.testing.assert_close(got, want)
    if training:
        torch.manual_seed(2)
        assert not torch.allclose(Gemma2Attention_fast_forward(attn, x, causal_mask = MASK)[0], want)


def test_a_checkpoint_replays_the_same_mask(attention):
    attn, x, _ = attention(0.25)
    grads = []
    for checkpointed in (False, True):
        attn.zero_grad()
        torch.manual_seed(1)
        X = x.clone().requires_grad_()

        def layer(X):
            return Gemma2Attention_fast_forward(attn, X, causal_mask = MASK)[0]

        if checkpointed:
            out = torch.utils.checkpoint.checkpoint(layer, X, use_reentrant = True)
        else:
            out = layer(X)
        out.square().sum().backward()
        grads.append([X.grad, *(p.grad for p in attn.parameters())])
    for plain, replayed in zip(*grads):
        assert torch.equal(plain, replayed)


@pytest.mark.parametrize("dropout, training", [(0.0, True), (0.25, False)])
def test_without_dropout_the_compiled_attention_is_called_as_before(
    attention, monkeypatch, dropout, training
):
    attn, x, _ = attention(dropout)
    attn.train(training)
    monkeypatch.setitem(flex_module._SOFTCAP_EAGER, "cpu", False)
    calls = []

    def compiled(*args):
        calls.append(len(args))
        return args[0].transpose(1, 2).reshape(2, TOKENS, 32)

    monkeypatch.setattr(flex_module, "_compiled_slow_attention_softcapping", compiled)
    Gemma2Attention_fast_forward(attn, x, causal_mask = MASK)
    assert calls == [7]


@pytest.mark.parametrize("dropout", [0.0, 0.25])
def test_flash_attention_gets_the_dropout_and_a_replay_takes_its_route(
    attention, monkeypatch, dropout
):
    attn, x, _ = attention(dropout)
    monkeypatch.setattr(gemma2_module, "HAS_FLASH_ATTENTION_SOFTCAPPING", True)
    monkeypatch.setattr(torch.Tensor, "is_cpu", property(lambda self: False))
    asked, seen = [], []

    def select(use_varlen, dropout_p):
        asked.append(dropout_p)
        return ad.FLASH_DENSE

    def run(*, config, context, Q, K, V):
        kwargs = config.flash_dense_kwargs, config.flash_varlen_kwargs
        seen.append(([k.get("dropout_p", 0.0) for k in kwargs], context.requires_grad))
        return Q.transpose(1, 2)

    monkeypatch.setattr(gemma2_module, "select_attention_backend", select)
    monkeypatch.setattr(gemma2_module, "run_attention", run)
    for grad in (False, True):
        with torch.set_grad_enabled(grad):
            Gemma2Attention_fast_forward(attn, x.clone().requires_grad_(grad))
    assert asked == [dropout] * 2
    assert seen == [([dropout] * 2, bool(dropout)), ([dropout] * 2, True)]


@pytest.mark.parametrize("dropout", [0.0, 0.25])
def test_block_compile_leaves_layers_with_dropout_eager(attention, monkeypatch, dropout):
    from unsloth.models import _block_compile as bc

    monkeypatch.delenv("UNSLOTH_COMPILE_DISABLE", raising = False)
    monkeypatch.delenv("UNSLOTH_BLOCK_COMPILE", raising = False)
    monkeypatch.setattr(
        gemma2_module, "fast_rms_layernorm", lambda norm, X, **_: X * norm.weight.add(1)
    )
    layers = torch.nn.ModuleList()
    for idx in range(3):
        attn, x, _ = attention(dropout)
        layer = Gemma2DecoderLayer(attn.config, idx % 2)
        layer.self_attn = attn
        layers.append(layer)
    for cls in {type(module) for module in layers.modules()}:
        for name, value in list(vars(cls).items()):
            if callable(value):
                monkeypatch.setattr(cls, name, value)
    monkeypatch.setattr(Gemma2Attention, "forward", Gemma2Attention_fast_forward)
    monkeypatch.setattr(
        Gemma2DecoderLayer, "forward", gemma2_module.Gemma2DecoderLayer_fast_forward
    )
    model = torch.nn.Module()
    model.layers = layers.train()
    ran, real = [], torch.compile

    def backend(graph, _):
        return lambda *args: ran.append(1) or graph(*args)

    def grads(checkpointed):
        model.zero_grad()
        torch.manual_seed(1)
        hidden = X = x.clone().requires_grad_()
        for layer in model.layers:

            def run(h, layer = layer):
                return layer(h, causal_mask = MASK)[0]

            hidden = (
                torch.utils.checkpoint.checkpoint(run, hidden, use_reentrant = True)
                if checkpointed
                else run(hidden)
            )
        hidden.square().sum().backward()
        return [X.grad, *(p.grad for p in model.parameters())]

    want = grads(False)
    with monkeypatch.context() as install:
        install.setattr(torch.cuda, "is_available", lambda: True)
        install.setattr(torch, "compile", lambda fn = None, **_: real(fn, backend = backend))
        assert bc.patch_block_compile(model)
    try:
        for checkpointed, calls in ((False, 3), (True, 6)):
            grads(checkpointed)
            ran.clear()
            got = grads(checkpointed)
            assert len(ran) == (0 if dropout else calls)
            for a, b in zip(got, want):
                torch.testing.assert_close(a, b)
    finally:
        torch._dynamo.reset()


def test_a_rate_that_only_the_config_has_is_ignored_and_said(attention, monkeypatch, capsys):
    attn, _, _ = attention(0.25)
    monkeypatch.setattr(Gemma2Attention, "forward", Gemma2Attention_fast_forward)
    model = torch.nn.Sequential(attn)
    ad.ignore_config_dropout(model)
    assert attn.attention_dropout == 0.0
    ad.note_ignored_dropout(SimpleNamespace(model = model, is_world_process_zero = lambda: True))
    assert "attention_dropout = 0.25" in capsys.readouterr().out
