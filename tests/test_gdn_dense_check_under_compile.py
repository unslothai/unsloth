# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""A packed first batch defers the GDN op's dense check. A later dense call traced by an enclosing
torch.compile must still run that check (without a graph break) and use the op, not fall back to
fla's Dynamo-disabled path. CPU stand-ins replace fla's kernels; the block wrapper and Dynamo are real."""

import sys
import types

import pytest
import torch
from torch._dynamo.testing import CompileCounterWithBackend
from torch._dynamo.utils import counters

from unsloth.models import _block_compile as B
from unsloth.models import _gdn_op as G

pytestmark = pytest.mark.skipif(G._gdn_chunk is None, reason = "needs torch.library.custom_op")


def _cpu_chunk(
    q,
    k,
    v,
    g,
    beta,
    scale,
    cu_seqlens = None,
):
    return (
        v * 2,
        q.clone(),
        torch.zeros(q.shape[:-1], dtype = torch.float32),
        k.clone(),
        torch.zeros(k.shape[:-1], dtype = torch.float32),
        g.to(torch.float32).clone(),
        k.new_zeros((*v.shape[:-1], 64)),
    )


def _cpu_chunk_bwd(
    qn,
    q_rstd,
    kn,
    k_rstd,
    v,
    g_cum,
    beta,
    A,
    do,
    scale,
    cu_seqlens = None,
):
    return (
        torch.zeros_like(qn),
        torch.zeros_like(kn),
        do * 2,
        torch.zeros_like(g_cum),
        torch.zeros_like(beta),
    )


class Mixer(torch.nn.Module):
    num_v_heads = num_k_heads = 1
    head_k_dim = head_v_dim = 4


@torch.compiler.disable
def _stock_fla(q, k, v, g, beta, **kwargs):
    return v * 2, None


@pytest.fixture
def harness(monkeypatch):
    lib = torch.library.Library("unsloth", "IMPL")
    lib.impl("qwen3_5_gdn_chunk_v2", _cpu_chunk, "CPU")
    lib.impl("qwen3_5_gdn_chunk_bwd", _cpu_chunk_bwd, "CPU")
    chunk = types.ModuleType("fla.ops.gated_delta_rule.chunk")
    for name in (
        "chunk_gated_delta_rule_fwd",
        "chunk_gated_delta_rule_bwd",
        "l2norm_fwd",
        "l2norm_bwd",
    ):
        setattr(chunk, name, lambda *a, **k: None)
    for name in ("fla", "fla.ops", "fla.ops.gated_delta_rule"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, chunk.__name__, chunk)
    monkeypatch.setattr(G, "_FLA", None)
    monkeypatch.setattr(G, "_VARLEN", [False])
    monkeypatch.setattr(G, "_DENSE", [None])
    for name, value in (
        ("_GDN_OP", [None]),
        ("_GDN_VARLEN", [False]),
        ("_GDN_DENSE", [True]),
        ("_GDN_DENSE_INPUTS", [None]),
    ):
        if hasattr(B, name):
            monkeypatch.setattr(B, name, value)
    monkeypatch.setattr(B, "_conv_self_check_for", lambda hidden: None)
    monkeypatch.setattr(B, "_route_sm_count", lambda: None)
    monkeypatch.setattr(B, "_route_fla_kernel", lambda: 1)
    monkeypatch.setattr(
        B, "_route_gdn_instance", lambda mixer: setattr(mixer, "_unsloth_gdn_routed", True)
    )
    monkeypatch.setattr(B, "_gdn_routed", lambda mixer: True)
    log = []

    def dense(*inputs):
        # Runs for real, even when Dynamo is tracing the caller: real tensors and real autograd.
        assert all(type(t) is torch.Tensor for t in inputs)
        x = inputs[2].detach().requires_grad_()
        out = torch.ops.unsloth.qwen3_5_gdn_chunk_v2(*inputs[:2], x, *inputs[3:], 0.5)[0]
        (grad,) = torch.autograd.grad(out.sum(), x)
        assert type(grad) is torch.Tensor and torch.equal(grad, torch.full_like(x, 2))
        log.append(("dense", tuple(inputs[0].shape[:2])))
        return True

    def packed(*inputs):
        log.append(("packed", tuple(inputs[0].shape[:2])))
        return True

    monkeypatch.setattr(G, "_self_check", dense)
    monkeypatch.setattr(G, "_self_check_varlen", packed)
    torch._dynamo.reset()
    counters.clear()
    yield log
    torch._dynamo.reset()
    lib._destroy()


def _layer(monkeypatch):
    class ToyDecoderLayer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear_attn = Mixer()
            self.scan = B._gdn_chunk_adapter(_stock_fla)

        def forward(
            self,
            x,
            cu_seqlens = None,
        ):
            v = x.unsqueeze(2)
            gate = v[..., 0]
            y, _ = self.scan(
                v, v, v, gate, gate, cu_seqlens = cu_seqlens, use_qk_l2norm_in_kernel = True
            )
            return y.squeeze(2) + x

    real_compile = torch.compile
    monkeypatch.setattr(torch, "compile", lambda fn, **kwargs: real_compile(fn, backend = "eager"))
    B._wrap(ToyDecoderLayer, {})
    monkeypatch.setattr(torch, "compile", real_compile)
    return ToyDecoderLayer().train()


def _step(fn, batch, length, packed):
    x = torch.ones(batch, length, 4, requires_grad = True)
    cu = torch.tensor([0, length // 2, length], dtype = torch.int32) if packed else None
    y = fn(x, cu_seqlens = cu)
    y.sum().backward()
    assert torch.equal(y, torch.full_like(x, 3))
    assert torch.equal(x.grad, torch.full_like(x, 3))


@pytest.mark.parametrize("fullgraph", [False, True])
def test_dense_after_packed_warmup_uses_the_op_under_enclosing_compile(
    harness, monkeypatch, fullgraph
):
    log = harness
    layer = _layer(monkeypatch)
    _step(layer, 1, 8, packed = True)  # eager packed warmup: packed checked, dense deferred
    assert [kind for kind, _ in log] == ["packed"]
    backend = CompileCounterWithBackend("aot_eager")
    wrapped = torch.compile(layer, backend = backend, fullgraph = fullgraph)
    for length in (8, 12):
        _step(wrapped, 1, length, packed = True)
    op_before = B._GDN_STATS["op"]
    fallback_before = B._GDN_STATS["fallback"]
    # Dense: previously fell to the disabled fla path (graph break, or Unsupported at fullgraph).
    _step(wrapped, 2, 8, packed = False)
    assert [kind for kind, _ in log] == ["packed", "dense"]
    assert B._GDN_DENSE[0] is True
    assert B._GDN_STATS["op"] > op_before and B._GDN_STATS["fallback"] == fallback_before
    assert sum(counters["graph_break"].values()) == 0
    frames = backend.frame_count
    # Later dense calls reuse the graph: the check ran before the trace read its result.
    _step(wrapped, 2, 8, packed = False)
    assert backend.frame_count == frames
    assert [kind for kind, _ in log] == ["packed", "dense"]


def test_dense_first_and_packed_only_runs_never_run_the_trace_check(harness, monkeypatch):
    log = harness
    calls = []
    real = getattr(B, "_check_gdn_dense_now", None)
    if real is not None:
        monkeypatch.setattr(B, "_check_gdn_dense_now", lambda ctx = None: calls.append(1) or real())
    layer = _layer(monkeypatch)
    _step(layer, 1, 8, packed = True)
    wrapped = torch.compile(layer, backend = "aot_eager", fullgraph = True)
    for length in (8, 12, 16):
        _step(wrapped, 1, length, packed = True)
    assert calls == [] and [kind for kind, _ in log] == ["packed"]


def test_deferred_dense_check_runs_at_a_bounded_shape(harness, monkeypatch):
    log = harness
    layer = _layer(monkeypatch)
    _step(layer, 1, 4096, packed = True)
    _step(layer, 4, 2048, packed = False)  # eager dense batch: the deferred check runs here
    max_b, max_t = B._GDN_DENSE_CHECK_SHAPE
    assert log[0] == ("packed", (1, 4096))
    assert log[1][0] == "dense" and log[1][1] == (max_b, max_t) and max_b * max_t < 4 * 2048
    assert B._GDN_DENSE[0] is True
