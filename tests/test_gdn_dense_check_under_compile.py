# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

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
    # The wrapper keeps the stock forward when block compile is off; CPU CI sets UNSLOTH_COMPILE_DISABLE=1.
    monkeypatch.delenv("UNSLOTH_COMPILE_DISABLE", raising = False)
    monkeypatch.delenv("UNSLOTH_BLOCK_COMPILE", raising = False)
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
    _step(layer, 1, 8, packed = True)
    assert [kind for kind, _ in log] == ["packed"]
    backend = CompileCounterWithBackend("aot_eager")
    wrapped = torch.compile(layer, backend = backend, fullgraph = fullgraph)
    for length in (8, 12):
        _step(wrapped, 1, length, packed = True)
    op_before = B._GDN_STATS["op"]
    fallback_before = B._GDN_STATS["fallback"]
    _step(wrapped, 2, 8, packed = False)
    assert [kind for kind, _ in log] == ["packed", "dense"]
    assert B._GDN_DENSE[0] is True
    assert B._GDN_STATS["op"] > op_before and B._GDN_STATS["fallback"] == fallback_before
    assert sum(counters["graph_break"].values()) == 0
    frames = backend.frame_count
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
    _step(layer, 4, 2048, packed = False)
    max_b, max_t = B._GDN_DENSE_CHECK_SHAPE
    assert log[0] == ("packed", (1, 4096))
    assert log[1][0] == "dense" and log[1][1] == (max_b, max_t) and max_b * max_t < 4 * 2048
    assert B._GDN_DENSE[0] is True


@pytest.mark.parametrize("blocked", [True, False])
def test_float32_on_rocm_gfx11_keeps_the_stock_path_after_a_bf16_check(
    harness, monkeypatch, blocked
):
    monkeypatch.setattr(B, "_rocm_fp32_fault_devices", lambda: frozenset({0}), raising = False)
    if blocked:
        monkeypatch.setattr(
            B, "_gdn_fp32_faults", lambda q: q.dtype == torch.float32, raising = False
        )
    layer = _layer(monkeypatch)
    x = torch.ones(1, 8, 4, dtype = torch.bfloat16, requires_grad = True)
    layer(x, cu_seqlens = torch.tensor([0, 4, 8], dtype = torch.int32)).sum().backward()
    wrapped = torch.compile(layer, backend = "aot_eager")
    op, fp32 = B._GDN_STATS["op"], B._GDN_STATS["fp32_torch"]
    _step(wrapped, 2, 8, packed = False)
    assert (B._GDN_STATS["op"] == op) == blocked
    # The stock (zoo torch) function still runs, inside its own opaque op: no graph break.
    assert (B._GDN_STATS["fp32_torch"] > fp32) == blocked
    assert sum(counters["graph_break"].values()) == 0
    op = B._GDN_STATS["op"]
    x = torch.ones(2, 8, 4, dtype = torch.bfloat16, requires_grad = True)
    wrapped(x).sum().backward()
    assert B._GDN_STATS["op"] > op


@pytest.mark.parametrize(
    "hip, archs, expected",
    [
        (None, ("gfx1151",), frozenset()),
        ("7.2", ("gfx942", "gfx950"), frozenset()),
        ("7.2", ("gfx942:sramecc+:xnack-", "gfx1151:xnack-", "gfx1100"), frozenset({1, 2})),
    ],
)
def test_rocm_fp32_fault_devices(monkeypatch, hip, archs, expected):
    monkeypatch.setattr(torch.version, "hip", hip)
    # Pinned so the installed wheel's own +rocm tag (AMD CI) cannot turn the hip=None case into ROCm.
    monkeypatch.setattr(torch, "__version__", "2.10.0+cpu")
    monkeypatch.setattr(torch.cuda, "device_count", lambda: len(archs))
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda index: types.SimpleNamespace(gcnArchName = archs[index]),
    )
    assert B._rocm_fp32_fault_devices() == expected
    monkeypatch.setattr(B, "_GDN_FP32_FAULTS", [expected])
    for index in range(len(archs)):
        for dtype in (torch.float32, torch.bfloat16, torch.float16):
            q = types.SimpleNamespace(dtype = dtype, device = torch.device("cuda", index))
            assert B._gdn_fp32_faults(q) == (dtype == torch.float32 and index in expected)
    assert not B._gdn_fp32_faults(torch.ones(1))


def test_rocm_fp32_fault_devices_reads_the_rocm_version_tag(monkeypatch):
    # A ROCm wheel that leaves torch.version.hip unset is still ROCm by its +rocm tag (rocm_build.is_rocm_torch).
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(torch, "__version__", "2.10.0+rocm7.2")
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda index: types.SimpleNamespace(gcnArchName = ("gfx942", "gfx1100")[index]),
    )
    assert B._rocm_fp32_fault_devices() == frozenset({1})
    monkeypatch.setattr(torch, "__version__", "2.10.0+cpu")
    assert B._rocm_fp32_fault_devices() == frozenset()
