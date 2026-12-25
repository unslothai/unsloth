# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""A non-reentrant checkpoint compares what its recompute saves with what the forward saved: both must run one graph."""

import threading

import pytest
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from unsloth.models import _block_compile as bc


@pytest.fixture
def ran(monkeypatch):
    """Block compile on the CPU: the graph number of every compiled call, and one entry per graph."""
    from torch._dynamo.backends.debugging import aot_eager_decomp_partition

    for key in ("UNSLOTH_BLOCK_COMPILE", "UNSLOTH_COMPILE_DISABLE", "UNSLOTH_FORCE_FLOAT32"):
        monkeypatch.delenv(key, raising = False)
    real_compile, calls, compiled = torch.compile, [], []

    def backend(gm, inputs):
        number = len(compiled)
        compiled.append(torch.is_grad_enabled())
        run = aot_eager_decomp_partition(gm, inputs)
        return lambda *args: calls.append(number) or run(*args)

    def compile(fn, **kwargs):
        kept = {k: v for k, v in kwargs.items() if k in ("isolate_recompiles", "recompile_limit")}
        return real_compile(fn, backend = backend, **kept)

    monkeypatch.setattr(torch, "compile", compile)
    torch._dynamo.reset()
    yield calls, compiled
    torch._dynamo.reset()


def _backward(loss):
    """In a thread of its own, as CUDA's backward runs."""
    errors = []

    def run():
        try:
            loss.backward()
        except Exception as e:
            errors.append(e)

    thread = threading.Thread(target = run)
    thread.start()
    thread.join()
    assert not errors, errors


@pytest.mark.skipif(
    not hasattr(torch._C._dynamo.eval_frame, "_set_lru_cache"),
    reason = "this torch always tries the last used graph first",
)
def test_recompute_runs_the_forward_graph_when_a_later_graph_fits_too(ran):
    calls, compiled = ran

    class TableDecoderLayer(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.up = nn.Linear(8, 8)
            self.table = torch.ones(width)

        def forward(
            self,
            hidden_states,
            attention_mask = None,
        ):
            return hidden_states + torch.tanh(self.up(hidden_states)) * self.table.sum()

    bc._wrap(TableDecoderLayer, {})
    layers = [TableDecoderLayer(width).train() for width in (3, 4, 5, 3)]
    for _ in range(2):
        h, forward = torch.randn(2, 6, 8, requires_grad = True), []
        for layer in layers:
            h = checkpoint(layer, h, use_reentrant = False)
            forward.append(calls[-1])  # the first call's trial ran before it
        calls.clear()
        _backward(h.sum())
        assert calls[::-1] == forward
    assert len(compiled) == 2, "both graphs must fit one layer, else this shows nothing"


@pytest.fixture
def one_rank():
    config = pytest.importorskip("torch.compiler.config")
    entry = getattr(config, "_config", {}).get("compile_on_one_rank")
    if entry is None:
        pytest.skip(reason = "this torch has no compile_on_one_rank")
    before = entry.env_value_force
    yield config, entry
    entry.env_value_force = before


def test_every_thread_reads_the_same_compile_on_one_rank(one_rank):
    """A compiled all-to-all guards on how torch stores this option: Inductor leaves a value behind in one thread only."""
    config, entry = one_rank
    bc.pin_compile_on_one_rank()
    seen = [entry.env_value_force]
    with config.patch(compile_on_one_rank = False):
        thread = threading.Thread(target = lambda: seen.append(entry.env_value_force))
        thread.start()
        thread.join()
    assert seen == [False, False] and config.compile_on_one_rank is False


def test_compile_on_one_rank_that_is_on_is_not_pinned(one_rank):
    """Torch turns the option off while it traces its patterns: a pinned True would stay on there."""
    config, _ = one_rank
    with config.patch(compile_on_one_rank = True):
        bc.pin_compile_on_one_rank()
        assert config.compile_on_one_rank is True
        with config.patch(compile_on_one_rank = False):
            assert config.compile_on_one_rank is False
