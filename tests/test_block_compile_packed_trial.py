# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""The grad-mode trial a block's no-grad call runs (it compiles the graph the checkpoint replay of that call
runs in backward) ran once per layer. A packed call that first came after another input set (a one-row padded
GRPO batch, SFT before GRPO, the packed reference of a PrefixGrouper step) got no trial, so its replay graph
compiled in a later backward, mid-run: GRPO Qwen3-0.6B 4-bit, B200, a 9 s backward-only stall at the first
packed training step. Each packed kwargs set now gets its own trial. CPU: no accelerator needed."""

import os
import sys

import pytest

torch = pytest.importorskip("torch")

sys.path.insert(0, os.path.dirname(__file__))

import test_block_compile_packed_recompile as P  # noqa: E402


@pytest.fixture(autouse = True)
def _block_env(monkeypatch):
    for key in ("UNSLOTH_BLOCK_COMPILE", "UNSLOTH_COMPILE_DISABLE", "UNSLOTH_FORCE_FLOAT32"):
        monkeypatch.delenv(key, raising = False)


def _layer_class():
    class Attention(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Linear(8, 8)

        def forward(
            self,
            hidden_states,
            position_ids = None,
            packed_seq_lengths = None,
            **kwargs,
        ):
            out = self.proj(hidden_states)
            if packed_seq_lengths is None:  # padded rows
                return out
            cu = torch.nn.functional.pad(packed_seq_lengths.cumsum(0), (1, 0))
            return out * (cu[-1].to(out.dtype) / hidden_states.shape[1])

    class TrialDecoderLayer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.self_attn = Attention()
            self.norm = torch.nn.LayerNorm(8)

        def forward(
            self,
            hidden_states,
            attention_mask = None,
            position_ids = None,
            **kwargs,
        ):
            return hidden_states + self.self_attn(
                self.norm(hidden_states), position_ids = position_ids, **kwargs
            )

    return TrialDecoderLayer


def _packed_kwargs(lengths):
    return dict(
        position_ids = torch.cat([torch.arange(n) for n in lengths])[None],
        packed_seq_lengths = torch.tensor(lengths, dtype = torch.int32),
    )


def test_first_packed_no_grad_call_after_a_padded_one_compiles_its_replay_graph(monkeypatch):
    M = P._load()
    counter = P._counted_compile(monkeypatch)
    torch._dynamo.reset()
    cls = _layer_class()
    M._wrap(cls, {})
    layer = cls().train()

    # A padded no-grad call first (a one-row padded batch): the layer's trial runs here.
    padded = torch.randn(2, 6, 8)
    with torch.no_grad():
        layer(padded, position_ids = torch.arange(6)[None].expand(2, 6))

    # A packed call, as a reentrant checkpoint runs it: no-grad forward, then the grad-mode replay.
    lengths = [5, 4, 3]
    with torch.no_grad():
        layer(torch.randn(1, sum(lengths), 8), **_packed_kwargs(lengths))
    before_replay = counter.frame_count
    x = torch.randn(1, sum(lengths), 8, requires_grad = True)
    layer(x, **_packed_kwargs(lengths)).sum().backward()
    replay_compiles = counter.frame_count - before_replay

    # A later packed batch (other document count) compiles nothing in either mode.
    lengths = [6, 6, 2, 2]
    before_later = counter.frame_count
    with torch.no_grad():
        layer(torch.randn(1, sum(lengths), 8), **_packed_kwargs(lengths))
    y = torch.randn(1, sum(lengths), 8, requires_grad = True)
    layer(y, **_packed_kwargs(lengths)).sum().backward()
    later_compiles = counter.frame_count - before_later
    torch._dynamo.reset()

    assert (
        replay_compiles == 0
    ), f"the packed replay compiled {replay_compiles} frame(s) in backward"
    assert later_compiles == 0, f"{later_compiles} recompiled frame(s) on a later packed batch"


def test_packed_trial_runs_once_per_kwargs_set(monkeypatch):
    M = P._load()
    P._counted_compile(monkeypatch)
    torch._dynamo.reset()
    cls = _layer_class()
    M._wrap(cls, {})
    layer = cls().train()
    for lengths in ([5, 4, 3], [6, 6, 2, 2], [7, 9]):
        with torch.no_grad():
            layer(torch.randn(1, sum(lengths), 8), **_packed_kwargs(lengths))
    torch._dynamo.reset()
    trials = layer.__dict__.get("_unsloth_block_packed_trials")
    assert trials is not None and len(trials) == 1


def test_rope_table_width_equal_to_the_packed_length_is_not_marked(monkeypatch):
    # A packed row passes the whole RoPE cos / sin cache [max_positions, head_dim]; a packed length equal to
    # head_dim (a two-row GRPO batch of 64-token rows, head_dim 128) marked its width dynamic: a new dim mark,
    # so the block recompiled forward and backward mid-run (B200 Qwen3-0.6B: 10 s at that step).
    M = P._load()
    marked = []
    monkeypatch.setattr(
        torch._dynamo, "maybe_mark_dynamic", lambda t, d: marked.append((tuple(t.shape), d))
    )
    table = torch.zeros(64, 16)
    M._mark_seq_dynamic(16, (torch.zeros(1, 16, 8), {"position_embeddings": (table, table)}), 1)
    assert marked == [((1, 16, 8), 1)]
    # A [batch, seq] float mask keeps its sequence mark.
    marked.clear()
    M._mark_seq_dynamic(16, (torch.zeros(2, 16, 8), {"m": torch.zeros(2, 16)}), 2)
    assert sorted(marked) == [((2, 16), 1), ((2, 16, 8), 1)]


def test_packed_length_equal_to_the_rope_width_does_not_recompile(monkeypatch):
    M = P._load()
    counter = P._counted_compile(monkeypatch)
    torch._dynamo.reset()

    class Attention(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Linear(8, 8)

        def forward(
            self,
            hidden_states,
            position_ids = None,
            position_embeddings = None,
            packed_seq_lengths = None,
            **kwargs,
        ):
            cos, _ = position_embeddings
            return self.proj(hidden_states) + cos[position_ids[0]][None, :, :8]

    class RopeDecoderLayer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.self_attn = Attention()

        def forward(
            self,
            hidden_states,
            attention_mask = None,
            position_ids = None,
            **kwargs,
        ):
            return hidden_states + self.self_attn(
                hidden_states, position_ids = position_ids, **kwargs
            )

    M._wrap(RopeDecoderLayer, {})
    layer = RopeDecoderLayer().train()
    table = torch.randn(64, 16)

    def step(lengths):
        x = torch.randn(1, sum(lengths), 8, requires_grad = True)
        kw = _packed_kwargs(lengths)
        layer(x, position_embeddings = (table, table), **kw).sum().backward()

    step([5, 4, 3])
    before = counter.frame_count
    step([8, 8])  # 16 tokens == the table width
    step([7, 6])
    extra = counter.frame_count - before
    torch._dynamo.reset()
    assert extra == 0, f"{extra} recompiled frame(s) when the packed length equals the RoPE width"
