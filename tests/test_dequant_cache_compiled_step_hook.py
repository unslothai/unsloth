# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""The dequant cache's global optimizer step hook must not graph-break a compiled optimizer step."""

import pytest
import torch
from unsloth.kernels import dequant_cache as dc


@pytest.fixture
def armed(monkeypatch):
    monkeypatch.setattr(dc, "_MODE", "auto")
    monkeypatch.setattr(dc, "_DISABLED", False)
    monkeypatch.setattr(dc, "_ACTIVE", 1, raising = False)
    dc._SEEN.add(0)
    yield
    dc._SEEN.discard(0)
    dc.clear_dequant_cache()


def _graph_breaks(step):
    from torch._dynamo.utils import counters

    torch._dynamo.reset()
    counters.clear()
    step()
    step()
    return dict(counters["graph_break"])


def test_a_compiled_optimizer_step_does_not_trace_the_hook(armed):
    # torch.optim's step itself graph-breaks on some torch versions: call the hook as its wrapper does.
    x = torch.randn(8, 8)

    def step():
        dc._on_optimizer_step(None, (), {})
        return x * 2

    breaks = _graph_breaks(torch.compile(step, backend = "eager"))
    assert sum(breaks.values()) == 0, breaks


def test_the_hook_still_runs_on_an_eager_step(armed, monkeypatch):
    calls = []
    monkeypatch.setattr(dc, "_auto_allowed", lambda: calls.append(1) or False)
    p = torch.nn.Parameter(torch.randn(4, 4))
    opt = torch.optim.SGD([p], lr = 0.1)
    p.grad = torch.ones_like(p)
    opt.step()
    assert calls, "the eager safe point no longer runs"
