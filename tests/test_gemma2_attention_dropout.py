# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import copy
from types import MethodType, SimpleNamespace

import pytest
import torch

import unsloth  # noqa: F401
import unsloth.kernels.flex_attention as flex_module
import unsloth.models.gemma2 as gemma2_module
import unsloth.models.llama as llama_module
import unsloth.utils.attention_dispatch as ad
from transformers import Gemma2Config
from transformers.models.gemma2.modeling_gemma2 import (
    Gemma2Attention,
    Gemma2DecoderLayer,
    Gemma2Model,
    Gemma2RMSNorm,
    Gemma2RotaryEmbedding,
    apply_rotary_pos_emb,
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


def _flash(monkeypatch):
    """flash-attn refuses softcapping with dropout, so no call may carry a rate."""
    calls = []

    def run(*, config, context, Q, K, V):
        assert not config.flash_dense_kwargs.get("dropout_p")
        assert not config.flash_varlen_kwargs.get("dropout_p")
        calls.append(context.requires_grad)
        return Q.transpose(1, 2)

    for module in (gemma2_module, llama_module):
        monkeypatch.setattr(module, "HAS_FLASH_ATTENTION_SOFTCAPPING", True)
    monkeypatch.setattr(torch.Tensor, "is_cpu", property(lambda self: False))
    monkeypatch.setattr(gemma2_module, "select_attention_backend", lambda *_: ad.FLASH_DENSE)
    monkeypatch.setattr(gemma2_module, "run_attention", run)
    return calls


def _model(monkeypatch, dropout):
    config = Gemma2Config(
        hidden_size = 32,
        intermediate_size = 64,
        num_attention_heads = 4,
        num_key_value_heads = 2,
        head_dim = 8,
        query_pre_attn_scalar = 8,
        num_hidden_layers = 4,
        sliding_window = 3,
        attn_logit_softcapping = 5.0,
        vocab_size = 64,
        attention_dropout = dropout,
    )
    config._attn_implementation = "eager"
    torch.manual_seed(0)
    model = Gemma2Model(config).train()
    stock = copy.deepcopy(model)
    fast = {
        Gemma2Attention: Gemma2Attention_fast_forward,
        Gemma2DecoderLayer: gemma2_module.Gemma2DecoderLayer_fast_forward,
        Gemma2Model: llama_module.LlamaModel_fast_forward,
    }
    norm = Gemma2RMSNorm.forward
    for module in (gemma2_module, llama_module):
        monkeypatch.setattr(module, "fast_rms_layernorm", lambda layer, X, **_: norm(layer, X))

    def rope(
        Q,
        K,
        cos,
        sin,
        position_ids = None,
    ):
        if position_ids is None:
            position_ids = torch.arange(Q.shape[2])[None]
        return apply_rotary_pos_emb(Q, K, cos[position_ids], sin[position_ids])

    monkeypatch.setattr(gemma2_module, "fast_rope_embedding", rope)
    model.max_seq_length = 32
    tables = model.rotary_emb(torch.zeros(1, 32, 32), torch.arange(32)[None])
    tables = tuple(table[0] for table in tables)
    del model.rotary_emb
    model.rotary_emb = SimpleNamespace(
        get_cached = lambda *_: tables, extend_rope_embedding = lambda *_, **__: None
    )
    for module in model.modules():
        if type(module) in fast:
            module.forward = MethodType(fast[type(module)], module)
        if isinstance(module, Gemma2Attention):
            module.num_key_value_groups = 2
            module.rotary_emb = model.rotary_emb
    return model, stock


def test_dropout_stays_off_flash_attention_also_after_an_evaluation_on_it(monkeypatch):
    model, stock = _model(monkeypatch, 0.25)
    ids = torch.randint(1, 64, (2, TOKENS))
    torch.manual_seed(1)
    want = stock(input_ids = ids, use_cache = False).last_hidden_state
    calls = _flash(monkeypatch)
    for mask in (None, torch.ones_like(ids)):
        model.eval()(input_ids = ids, attention_mask = mask, use_cache = False)
        assert len(calls) == 4
        calls.clear()
        model.train()
        torch.manual_seed(1)
        got = model(input_ids = ids, attention_mask = mask, use_cache = False).last_hidden_state
        assert not calls
        torch.testing.assert_close(got, want)
    for layer in model.layers:
        layer.self_attn.attention_dropout = 0.0
    model(input_ids = ids, use_cache = False)
    assert len(calls) == 4


@pytest.mark.parametrize("masked", [False, True])
def test_packed_documents_stay_apart_with_dropout(monkeypatch, masked):
    model, _ = _model(monkeypatch, 1e-9)
    model._unsloth_keep_padding_mask = masked
    _flash(monkeypatch)
    ids = torch.randint(1, 64, (1, TOKENS + 5))
    documents = ids.split([5, TOKENS], dim = 1)
    alone = [model(input_ids = d, use_cache = False).last_hidden_state for d in documents]
    packed = model(
        input_ids = ids,
        position_ids = torch.cat([torch.arange(5), torch.arange(TOKENS)])[None],
        packed_seq_lengths = torch.tensor([5, TOKENS], dtype = torch.int32),
        attention_mask = torch.ones_like(ids) if masked else None,
        use_cache = False,
    ).last_hidden_state
    torch.testing.assert_close(packed, torch.cat(alone, dim = 1))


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
