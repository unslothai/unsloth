# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""torch 2.10/2.11 can't trace a bool-indexed tuple."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_BACKEND = Path(__file__).resolve().parents[1]
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))


@pytest.fixture()
def armed(monkeypatch):
    torch = pytest.importorskip("torch")
    from core.inference import diffusion_convrot_quant as cq

    calls = []

    def handle(prefix, gate, group, v2):
        calls.append(prefix is None)
        return gate * 2, gate.sum(-1)

    monkeypatch.setattr(cq, "_GELU_HANDLE", handle)
    monkeypatch.setattr(cq, "producer_layout_ok", lambda *a: True)
    monkeypatch.setitem(cq._GELU_DEVICE, None, True)
    # Rows to engage: 8 with prefix, 32 without.
    monkeypatch.setitem(cq._GELU_DEVICE_MIN_ROWS, None, (8, 32))
    yield torch, cq, calls


def _route(cq):
    def f(prefix, gate):
        out = cq.convrot_gelu_act_quant(prefix, gate, 256, True)
        return gate + 1 if out is None else out[0]

    return f


@pytest.mark.parametrize("fullgraph", [True, False])
def test_the_armed_gate_traces_in_one_graph(armed, fullgraph):
    torch, cq, calls = armed
    from torch._dynamo.testing import CompileCounter

    torch._dynamo.reset()
    counter = CompileCounter()
    fn = torch.compile(_route(cq), backend = counter, fullgraph = fullgraph)
    gate, prefix = torch.randn(16, 512), torch.randn(16, 64)
    assert torch.equal(fn(prefix, gate), gate * 2)
    assert torch.equal(fn(None, gate), gate + 1)
    assert counter.frame_count == 2
    assert calls == [False]
    torch._dynamo.reset()


def test_the_gate_reads_the_threshold_for_its_layout(armed):
    torch, cq, calls = armed
    gate = torch.randn(40, 512)
    assert cq.convrot_gelu_act_quant(None, gate, 256, True) is not None
    assert cq.convrot_gelu_act_quant(None, gate[:16], 256, True) is None
    assert cq.convrot_gelu_act_quant(torch.randn(16, 64), gate[:16], 256, True) is not None
    assert calls == [True, False]
