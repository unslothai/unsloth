# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""One moment without free memory must not switch a decode graph or packed attention off for the session."""

import types

import pytest

import unsloth  # noqa: F401  (must precede transformers)
import torch

pytest.importorskip("triton")

import unsloth.kernels.decode_attention as D
import unsloth.models._decode_graphs as G
import unsloth.optimizers.muon as M
import unsloth.utils.attention_dispatch as A
import unsloth.utils.hf_packed_attention as H
from tests.test_decode_host_reads import _generate, _model
from tests.test_decode_padded_rollouts import _batch, graphs  # noqa: F401

KEY = (0, torch.bfloat16, 64, 8, 2, None)


# The second is what a card without a free byte gives: torch.AcceleratorError in torch 2.8 and later.
_ERRORS = [
    (torch.cuda.OutOfMemoryError, "CUDA out of memory. Tried to allocate 2.00 MiB"),
    (getattr(torch, "AcceleratorError", RuntimeError), "CUDA error: out of memory"),
]


@pytest.fixture(params = _ERRORS, ids = ["allocator", "driver"], autouse = True)
def error(request):
    global _error
    _error = request.param
    return request.param


def _raise():
    kind, message = _error
    try:
        raise kind(message)
    except TypeError:  # AcceleratorError wants an error code in some versions
        raise RuntimeError(message) from None


def _oom(*args, **kwargs):
    _raise()


def _fail():
    raise RuntimeError("simulated")


def _calls(model, batch, n):
    return [_generate(model, 20, **batch) for _ in range(n)]


def test_the_padded_graph_comes_back_after_an_oom(graphs, monkeypatch):  # noqa: F811
    model, _ = _model("qwen3", monkeypatch)
    batch = _batch(0, 4, 2)
    monkeypatch.setattr(G, "ENABLED", False)
    eager = _generate(model, 20, **batch)
    monkeypatch.setattr(G, "ENABLED", True)
    attend = D.decode_attention
    monkeypatch.setattr(D, "decode_attention", _oom)
    assert torch.equal(_generate(model, 20, **batch), eager)
    assert graphs.captured == [
        (3, False)
    ], graphs.captured  # this answer goes on with the other graph
    monkeypatch.setattr(D, "decode_attention", attend)
    assert all(torch.equal(out, eager) for out in _calls(model, batch, 3))
    stats = G.stats(model)
    assert stats["padded_off"] is None and stats["disabled"] is None, stats
    assert (
        graphs.captured[-1] == (3, True) and graphs.captured.count((3, True)) == 1
    ), graphs.captured


@pytest.mark.parametrize("pads", [(0, 4, 2), (0, 0)])
def test_the_plain_graph_comes_back_after_an_oom(pads, graphs, monkeypatch):  # noqa: F811
    model, _ = _model("qwen3", monkeypatch)
    batch = _batch(*pads)
    monkeypatch.setattr(G, "PADDED_GRAPH", False)
    monkeypatch.setattr(G, "ENABLED", False)
    eager = _generate(model, 20, **batch)
    monkeypatch.setattr(G, "ENABLED", True)
    capture = G._capture
    monkeypatch.setattr(G, "_capture", _oom)
    assert torch.equal(_generate(model, 20, **batch), eager)
    monkeypatch.setattr(G, "_capture", capture)
    assert all(torch.equal(out, eager) for out in _calls(model, batch, 3))
    assert G.stats(model)["disabled"] is None
    assert graphs.captured == [(len(pads), False)], graphs.captured


def test_a_card_that_stays_full_pays_for_few_tries(graphs, monkeypatch):  # noqa: F811
    model, _ = _model("qwen3", monkeypatch)
    monkeypatch.setattr(G, "ENABLED", True)
    monkeypatch.setattr(G, "PADDED_GRAPH", False)
    tries = []
    monkeypatch.setattr(G, "_capture", lambda *args: (tries.append(1), _oom()))
    _calls(model, _batch(0, 4, 2), 40)
    assert len(tries) == 6, len(tries)  # calls 1, 2, 4, 8, 16 and 32


@pytest.mark.parametrize("probe", ["_packed_varlen_ok_eager", "_packed_static_ok_eager"])
def test_packed_attention_is_asked_again_after_an_oom(probe, monkeypatch):
    caches = {
        "_packed_varlen_ok_eager": "_PACKED_VARLEN_OK",
        "_packed_static_ok_eager": "_PACKED_STATIC_OK",
    }
    cache = {}
    monkeypatch.setattr(A, caches[probe], cache)
    monkeypatch.setattr(torch.cuda, "get_device_capability", _oom)
    monkeypatch.setattr(torch, "Generator", _oom)
    assert getattr(A, probe)(*KEY) is False and cache == {}


def test_varlen_in_a_graph_is_asked_again_after_an_oom(monkeypatch):
    monkeypatch.setattr(H, "_VARLEN_IN_GRAPH", {})
    monkeypatch.setattr(H, "_torch_varlen", _oom)
    assert H._varlen_in_graph_eager(*KEY) is False and H._VARLEN_IN_GRAPH == {}
    monkeypatch.setattr(H, "_torch_varlen", lambda device: None)
    assert H._varlen_in_graph_eager(*KEY) is False and list(H._VARLEN_IN_GRAPH.values()) == [False]


@pytest.mark.parametrize("memory", [True, False])
def test_muon_fused_update_comes_back_after_an_oom(memory, monkeypatch):
    calls = []

    def apply_(p, out, keep, alpha):
        calls.append(p.shape)
        if len(calls) == 2:
            _raise() if memory else _fail()
        p.mul_(1.0 if keep is None else keep).add_(out, alpha = alpha)

    broken = []
    monkeypatch.setattr(M, "_FUSED_APPLY_BROKEN", broken)
    monkeypatch.setattr(M, "_apply_kernel", lambda: types.SimpleNamespace(apply_ = apply_))

    def run(fused):
        monkeypatch.setattr(M, "_fused_apply_ok", lambda *args: fused and not broken)
        generator = torch.Generator().manual_seed(0)
        params = [torch.nn.Parameter(torch.randn(32, 16, generator = generator)) for _ in range(3)]
        optimizer = M.UnslothMuon([{"params": params, "use_muon": True}], lr = 1e-2)
        for _ in range(2):
            for p in params:
                p.grad = torch.randn(p.shape, generator = generator)
            optimizer.step()
        return params

    for want, got in zip(run(False), run(True)):
        torch.testing.assert_close(got, want)
    # The failing call and one finished before it; the next step takes the kernel again only after an OOM.
    assert len(calls) == (5 if memory else 2), len(calls)
    assert len(broken) == (not memory)
