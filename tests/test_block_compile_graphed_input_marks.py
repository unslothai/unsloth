# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""The CUDA-graphed block region gets its grad-mode input through an identity autograd view. Only inputs
whose gradient must leave the pool (a leaf, a checkpoint recompute) took that view, and it dropped the
input's dim markings, so the region compiled once on an unmarked view and recompiled the first time a
marked plain input arrived (guard "_has_dynamo_dim_marking is present on runtime tensor but was absent
at compile time", then the view's _base guards). Which kind a layer gets changes with the layers
checkpointing keeps, so the recompile landed mid training. CPU: no accelerator needed."""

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
    class GraphedDecoderLayer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Linear(8, 8)
            self.norm = torch.nn.LayerNorm(8)

        def forward(
            self,
            hidden_states,
            attention_mask = None,
            position_ids = None,
            **kwargs,
        ):
            return hidden_states + self.proj(self.norm(hidden_states))

    return GraphedDecoderLayer


def _input(kind, embed, batch, seq):
    if kind == "leaf":
        # Gradient must leave the pool: the region gets the cloning view.
        return torch.randn(batch, seq, 8, requires_grad = True)
    # Embedding output: its gradient is fresh memory, so no clone is needed.
    return embed(torch.randint(0, 50, (batch, seq)))


@pytest.mark.parametrize(
    "kinds",
    [
        ("leaf", "embed", "leaf", "embed", "embed", "leaf"),
        ("embed", "leaf", "embed", "leaf", "leaf", "embed"),
    ],
)
def test_graphed_region_compiles_once_whichever_input_kind_comes_first(monkeypatch, kinds):
    M = P._load()
    counter = P._counted_compile(monkeypatch)
    graphed_calls = [0]
    real_graphed_call = M._graphed_call

    def counted_graphed_call(*args, **kwargs):
        graphed_calls[0] += 1
        return real_graphed_call(*args, **kwargs)

    monkeypatch.setattr(M, "_graphed_call", counted_graphed_call)
    torch._dynamo.reset()
    cls = _layer_class()
    M._wrap(cls, {"triton.cudagraphs": True})
    layer = cls().train()
    embed = torch.nn.Embedding(50, 8)
    frames = []
    for kind in kinds:
        x = _input(kind, embed, 1, 6)
        layer(x, position_ids = torch.arange(6)[None]).sum().backward()
        frames.append(counter.frame_count)
    torch._dynamo.reset()
    # The graphed path ran on every call (a silent fall back to the plain region proves nothing).
    assert graphed_calls[0] == len(kinds)
    assert M._CUDAGRAPH_STATE["off"] is None
    assert frames == [1] * len(kinds), f"recompiled mid run: frames after each step {frames}"


def test_clone_grad_view_keeps_dim_marks_and_gradients():
    M = P._load()
    for clone in (True, False):
        x = torch.randn(2, 5, 8, requires_grad = True)
        torch._dynamo.maybe_mark_dynamic(x, 1)
        torch._dynamo.maybe_mark_dynamic(x, 0)
        y = M._clone_grad(x, clone = clone)
        assert y._is_view() and y is not x
        assert getattr(y, "_dynamo_weak_dynamic_indices", None) == {0, 1}
        assert getattr(y, "_has_dynamo_dim_marking", False) is True
        # A copy, not a shared set: marking the view later must not mark the caller's tensor.
        assert y._dynamo_weak_dynamic_indices is not x._dynamo_weak_dynamic_indices
        (y * 3).sum().backward()
        assert torch.equal(x.grad, torch.full_like(x, 3.0))
    plain = torch.randn(2, 5, 8, requires_grad = True)
    assert not hasattr(M._clone_grad(plain, clone = False), "_has_dynamo_dim_marking")
