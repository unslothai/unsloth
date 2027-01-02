# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import types

import pytest

import unsloth  # noqa: F401  (must precede transformers)
import unsloth.models.llama as llama_module

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

N_LAYERS = 4


class _WindowLayer(torch.nn.Module):
    def __init__(self, idx, seen, dropout):
        super().__init__()
        self.idx = idx
        self.seen = seen
        self.weight = torch.nn.Parameter(torch.full((1,), 1.0 + 0.1 * idx))
        self.self_attn = types.SimpleNamespace(rotary_emb = None, attention_dropout = dropout)

    def forward(
        self,
        hidden_states,
        causal_mask = None,
        *args,
        **kwargs,
    ):
        sliding = kwargs.get("use_sliding_window")
        self.seen.append((self.idx, sliding))
        scale = 2.0 if sliding else 3.0
        update = torch.sin(hidden_states * self.weight * scale)
        return (hidden_states + torch.dropout(update, self.self_attn.attention_dropout, True),)


def _run(gradient_checkpointing, monkeypatch, dropout):
    # transformers >= 4.53 Gemma2 layers take the other branch, so force this one.
    monkeypatch.setattr(llama_module, "GradientCheckpointingLayer", type(None))
    monkeypatch.setattr(llama_module, "fast_rms_layernorm", lambda norm, X, **_: norm(X))
    config = transformers.Gemma2Config(
        vocab_size = 32,
        hidden_size = 8,
        intermediate_size = 16,
        num_hidden_layers = N_LAYERS,
        num_attention_heads = 2,
        num_key_value_heads = 1,
        head_dim = 4,
        sliding_window = 4,
    )
    torch.manual_seed(0)
    model = transformers.Gemma2Model(config)
    model.train()
    del model.rotary_emb
    seen = []
    model.layers = torch.nn.ModuleList([_WindowLayer(i, seen, dropout) for i in range(N_LAYERS)])
    model.max_seq_length = 64
    model.gradient_checkpointing = gradient_checkpointing
    input_ids = torch.randint(1, 32, (1, 6))
    out = llama_module.LlamaModel_fast_forward(
        model, input_ids = input_ids, attention_mask = None, use_cache = False
    )
    out.last_hidden_state.float().pow(2).sum().backward()
    grads = [layer.weight.grad.clone() for layer in model.layers]
    return seen, grads


@pytest.mark.parametrize("dropout", (0.0, 0.25))
def test_replay_uses_each_layers_sliding_window_and_dropout(monkeypatch, dropout):
    seen, grads = _run(True, monkeypatch, dropout)
    _, eager = _run(False, monkeypatch, dropout)
    torch.testing.assert_close(torch.cat(grads), torch.cat(eager))
    forward, replay = seen[:N_LAYERS], seen[N_LAYERS:]
    assert forward == [(i, i % 2 == 0) for i in range(N_LAYERS)]
    assert sorted(replay) == forward, replay
