# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""A checkpointed layer is compiled once for its replay: the trial before the first forward builds the replay's graph."""

import contextlib
import os
import sys

import pytest

torch = pytest.importorskip("torch")
zoo_gc = pytest.importorskip("unsloth_zoo.gradient_checkpointing")

sys.path.insert(0, os.path.dirname(__file__))

import test_block_compile_packed_recompile as P  # noqa: E402


@pytest.fixture(autouse = True)
def _block_env(monkeypatch):
    for key in ("UNSLOTH_BLOCK_COMPILE", "UNSLOTH_COMPILE_DISABLE", "UNSLOTH_FORCE_FLOAT32"):
        monkeypatch.delenv(key, raising = False)


def _layer_class(reads_state):
    class CheckpointedDecoderLayer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.up = torch.nn.Linear(8, 16)
            self.down = torch.nn.Linear(16, 8)

        def forward(
            self,
            hidden_states,
            attention_mask = None,
            position_ids = None,
            **kwargs,
        ):
            h = self.up(hidden_states)
            # What the experts of an MoE model do: keep or rebuild their weights, the same numbers either way.
            if reads_state and zoo_gc.in_gradient_checkpoint_recompute():
                h = h.relu()
            else:
                h = h.clamp_min(0)
            return hidden_states + self.down(h)

    return CheckpointedDecoderLayer


def _run(layer, x):
    return layer(x, position_ids = torch.arange(x.shape[1])[None])


def _step(layer, x, checkpoint):
    x = x.detach().requires_grad_()
    if checkpoint == "unsloth":
        out = zoo_gc.Unsloth_Gradient_Checkpointer.apply(lambda h: _run(layer, h), x)
    elif checkpoint == "torch":
        out = torch.utils.checkpoint.checkpoint(lambda h: _run(layer, h), x, use_reentrant = False)
    else:
        out = _run(layer, x)
    out.sum().backward()
    return x.grad


def _frames(
    monkeypatch,
    reads_state,
    checkpoint,
    no_grad_first = False,
):
    """(graphs built after each of three steps, trials that ran in the replay state); gradients as the plain layer's."""
    M = P._load()
    replay_trials = []
    as_replay = getattr(M, "_as_checkpoint_replay", contextlib.nullcontext)

    def counted():
        state = as_replay()
        replay_trials.append(not isinstance(state, contextlib.nullcontext))
        return state

    monkeypatch.setattr(M, "_as_checkpoint_replay", counted, raising = False)
    counter = P._counted_compile(monkeypatch)
    torch._dynamo.reset()
    plain_class, cls = _layer_class(reads_state), _layer_class(reads_state)
    M._wrap(cls, {})
    torch.manual_seed(0)
    layer, plain = cls().train(), plain_class().train()
    plain.load_state_dict(layer.state_dict())
    frames = []
    try:
        if no_grad_first:
            with torch.no_grad():
                _run(layer, torch.randn(1, 6, 8))
        for seed in range(3):
            x = torch.randn(1, 6, 8, generator = torch.Generator().manual_seed(seed))
            got = _step(layer, x, checkpoint)
            frames.append(counter.frame_count)
            torch.testing.assert_close(got, _step(plain, x, None))
    finally:
        torch._dynamo.reset()
    for a, b in zip(layer.parameters(), plain.parameters()):
        torch.testing.assert_close(a.grad, b.grad)
    assert zoo_gc.in_gradient_checkpoint_recompute() is False
    return frames, sum(replay_trials)


@pytest.mark.parametrize("reads_state", [True, False], ids = ["moe", "dense"])
def test_the_replay_uses_the_graph_of_the_trial(monkeypatch, reads_state):
    # One graph without gradients, one with.
    assert _frames(monkeypatch, reads_state, "unsloth") == ([2, 2, 2], 1)


@pytest.mark.parametrize("checkpoint", [None, "torch"])
def test_layers_without_a_replay_state_keep_their_trial(monkeypatch, checkpoint):
    # A reference pass or an evaluation first, then training without unsloth_zoo's checkpoint (none at all, a layer that
    # keeps its activations, torch's own): the trial's graph is the one training uses.
    assert _frames(monkeypatch, True, checkpoint, no_grad_first = True) == ([2, 2, 2], 0)


def test_packed_gguf_layers_use_the_graph_of_the_trial(monkeypatch):
    # gguf_packed mirrors unsloth_zoo's marker into a flag of its own that its compiled Linears read.
    try:
        from unsloth.models import gguf_packed as gguf
    except ImportError as e:
        pytest.skip(f"unsloth does not import here: {e}")
    if not gguf._mirror_checkpoint_recompute():
        pytest.skip("unsloth_zoo has no recompute marker")
    monkeypatch.setattr(
        zoo_gc, "in_gradient_checkpoint_recompute", lambda: gguf._IN_CHECKPOINT_RECOMPUTE[0]
    )
    assert _frames(monkeypatch, True, "unsloth") == ([2, 2, 2], 1)
    assert gguf._IN_CHECKPOINT_RECOMPUTE[0] is False
