# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""ROCm gfx11 float32 gated delta under torch.compile, on CPU.

fla's float32 kernels fault on gfx11, so the block adapter sends float32 to zoo's pure-torch path.
That path sits behind torch.compiler.disable, logs once and loops over packed documents in Python:
called inline it breaks the graph (fullgraph=True raises). It must run as one opaque op instead,
with the same numbers as calling zoo's path eagerly. The device decision is stubbed (float32 only).
"""

import os

import pytest
import torch
from torch._dynamo.testing import CompileCounterWithBackend

os.environ.setdefault("UNSLOTH_VENDORED_FLA_NO_AUTORUN", "1")

from unsloth.models import _block_compile as B
from unsloth.models import _gdn_op as G

try:
    from unsloth_zoo.temporary_patches import fla_vendor
except ImportError as _e:
    pytest.skip(f"unsloth_zoo unavailable: {_e}", allow_module_level = True)
if not hasattr(fla_vendor, "_make_rocm_fp32_chunk_gated_delta_rule"):
    pytest.skip("unsloth_zoo predates the ROCm gfx11 float32 path", allow_module_level = True)
if fla_vendor._torch_reference_gated_delta_rule() is None:
    pytest.skip("transformers has no torch gated delta reference", allow_module_level = True)

HEADS, DIM = 2, 16


def _fla_kernel(
    q,
    k,
    v,
    g,
    beta = None,
    scale = None,
    initial_state = None,
    output_final_state = False,
    use_qk_l2norm_in_kernel = False,
    cu_seqlens = None,
    **kwargs,
):
    raise AssertionError("float32 on gfx11 must never reach fla's kernels")


@pytest.fixture
def scan(monkeypatch):
    # The faulting-device decision, stubbed: every float32 tensor sits on a "gfx11" GPU.
    monkeypatch.setattr(
        fla_vendor,
        "_rocm_fp32_on_faulting_gpu",
        lambda *ts: any(isinstance(t, torch.Tensor) and t.dtype == torch.float32 for t in ts),
    )
    monkeypatch.setitem(fla_vendor._rocm_fp32_state, "logged", False)
    monkeypatch.setattr(B, "_GDN_OP", [True])
    monkeypatch.setattr(B, "_gdn_fp32_faults", lambda q: q.dtype == torch.float32)
    monkeypatch.setattr(B, "_GDN_FP32_FAULTS", [frozenset({0})])
    monkeypatch.setattr(B, "_GDN_STATS", dict.fromkeys(B._GDN_STATS, 0))
    # As zoo installs it: behind torch.compiler.disable.
    public = torch.compiler.disable(fla_vendor._make_rocm_fp32_chunk_gated_delta_rule(_fla_kernel))
    torch._dynamo.reset()
    yield B._gdn_chunk_adapter(public)
    torch._dynamo.reset()


def _inputs(batch, length, seed):
    gen = torch.Generator().manual_seed(seed)
    q, k, v = (torch.randn(batch, length, HEADS, DIM, generator = gen) for _ in range(3))
    g = -0.1 * torch.rand(batch, length, HEADS, generator = gen)
    beta = torch.rand(batch, length, HEADS, generator = gen)
    return [t.requires_grad_() for t in (q, k, v, g, beta)]


def _reference(args, cu_seqlens):
    return fla_vendor._rocm_fp32_chunk_gated_delta_rule(
        *args, use_qk_l2norm_in_kernel = True, cu_seqlens = cu_seqlens
    )[0]


def _check(compiled, batch, length, cu_seqlens, seed):
    args = _inputs(batch, length, seed)
    ref_args = [t.detach().clone().requires_grad_() for t in args]
    y = compiled(*args, cu_seqlens)
    ref = _reference(ref_args, cu_seqlens)
    dy = torch.randn(y.shape, generator = torch.Generator().manual_seed(seed + 100))
    torch.autograd.backward(y, dy)
    torch.autograd.backward(ref, dy)
    assert y.dtype == torch.float32
    torch.testing.assert_close(y, ref, rtol = 1e-5, atol = 1e-5)
    for a, b in zip(args, ref_args):
        torch.testing.assert_close(a.grad, b.grad, rtol = 1e-5, atol = 1e-5)


def _block(scan):
    def block(
        q,
        k,
        v,
        g,
        beta,
        cu_seqlens = None,
    ):
        out, _ = scan(
            q * 1.0, k, v, g = g, beta = beta, use_qk_l2norm_in_kernel = True, cu_seqlens = cu_seqlens
        )
        return out * 2.0

    return block


@pytest.mark.parametrize("backend", ["aot_eager", "inductor"])
def test_fp32_dense_compiles_fullgraph_as_one_frame(scan, backend):
    counter = CompileCounterWithBackend(backend)
    compiled = torch.compile(_block(scan), backend = counter, fullgraph = True, dynamic = True)
    eager = _block(scan)
    recomputes = G._FP32_RECOMPUTES[0]
    for i, length in enumerate((8, 16, 24)):
        args = _inputs(2, length, i)
        ref_args = [t.detach().clone().requires_grad_() for t in args]
        y = compiled(*args)
        ref = eager(*ref_args)
        y.sum().backward()
        ref.sum().backward()
        torch.testing.assert_close(y, ref, rtol = 1e-5, atol = 1e-5)
        for a, b in zip(args, ref_args):
            torch.testing.assert_close(a.grad, b.grad, rtol = 1e-5, atol = 1e-5)
    # One graph, no recompile across lengths, and the log + counter ran eagerly inside the op.
    assert counter.frame_count == 1, counter.frame_count
    # The backward reused the forward's autograd graph: no second forward.
    assert G._FP32_RECOMPUTES[0] == recomputes
    assert B._GDN_STATS["fp32_torch"] >= 1 and B._GDN_STATS["fallback"] == 0
    assert fla_vendor._rocm_fp32_state["logged"]


def test_fp32_dense_matches_zoo_path(scan):
    compiled = torch.compile(scan, backend = "aot_eager", fullgraph = True, dynamic = True)

    def call(q, k, v, g, beta, cu_seqlens):
        return compiled(q, k, v, g = g, beta = beta, use_qk_l2norm_in_kernel = True)[0]

    for i, length in enumerate((8, 70)):
        _check(call, 2, length, None, i)


def test_fp32_packed_compiles_fullgraph(scan):
    counter = CompileCounterWithBackend("aot_eager")
    compiled = torch.compile(scan, backend = counter, fullgraph = True, dynamic = True)

    def call(q, k, v, g, beta, cu_seqlens):
        return compiled(
            q, k, v, g = g, beta = beta, use_qk_l2norm_in_kernel = True, cu_seqlens = cu_seqlens
        )[0]

    recomputes = G._FP32_RECOMPUTES[0]
    for i, cuts in enumerate(([0, 5, 12, 20], [0, 3, 3, 9, 20])):
        _check(call, 1, 20, torch.tensor(cuts, dtype = torch.int32), 10 + i)
    assert counter.frame_count == 1, counter.frame_count
    assert G._FP32_RECOMPUTES[0] == recomputes


def test_fp32_no_grad_keeps_no_graph(scan):
    compiled = torch.compile(_block(scan), backend = "aot_eager", fullgraph = True, dynamic = True)
    args = [t.detach() for t in _inputs(2, 8, 0)]
    with torch.no_grad():
        y = compiled(*args)
    ref = _block(scan)(*args)
    torch.testing.assert_close(y, ref.detach(), rtol = 1e-5, atol = 1e-5)
    assert "_unsloth_fp32_graph" not in y.untyped_storage().__dict__ and not y.requires_grad


def test_fp32_training_output_is_the_scan_buffer(scan):
    # The op returns the torch path's own output, with no copy alive beside it.
    assert G._edge_outputs()
    fn_id = G.fp32_fn_id(scan.__wrapped__)
    args = _inputs(2, 8, 0)
    ref_args = [t.detach().clone().requires_grad_() for t in args]
    y = torch.ops.unsloth.qwen3_5_gdn_fp32_torch(*args, fn_id, 1)
    handle, _ = y.untyped_storage().__dict__["_unsloth_fp32_graph"]
    assert isinstance(handle, torch.autograd.graph.GradientEdge)
    ref = _reference(ref_args, None)
    dy = torch.randn(y.shape, generator = torch.Generator().manual_seed(1))
    torch.autograd.backward(y, dy)
    torch.autograd.backward(ref, dy)
    assert "_unsloth_fp32_graph" not in y.untyped_storage().__dict__
    torch.testing.assert_close(y, ref, rtol = 1e-5, atol = 1e-5)
    for a, b in zip(args, ref_args):
        torch.testing.assert_close(a.grad, b.grad, rtol = 1e-5, atol = 1e-5)


def _grads_match(compiled, scan, run):
    args = _inputs(2, 8, 0)
    ref_args = [t.detach().clone().requires_grad_() for t in args]
    run(compiled, args).sum().backward()
    _block(scan)(*ref_args).sum().backward()
    for a, b in zip(args, ref_args):
        torch.testing.assert_close(a.grad, b.grad, rtol = 1e-5, atol = 1e-5)


@pytest.mark.parametrize("backend", ["aot_eager", "inductor"])
def test_fp32_copying_saved_tensor_hooks(scan, backend):
    # Activation offloading copies the saved output to new storage: the backward runs the torch path again.
    compiled = torch.compile(_block(scan), backend = backend, fullgraph = True, dynamic = True)

    def run(fn, args):
        with torch.autograd.graph.saved_tensors_hooks(lambda t: t.clone(), lambda t: t):
            return fn(*args)

    _grads_match(compiled, scan, run)


def test_fp32_hooks_installed_after_compiling(scan):
    compiled = torch.compile(_block(scan), backend = "aot_eager", fullgraph = True, dynamic = True)
    _grads_match(compiled, scan, lambda fn, args: fn(*args))

    def run(fn, args):
        with torch.autograd.graph.saved_tensors_hooks(lambda t: t.clone(), lambda t: t):
            return fn(*args)

    _grads_match(compiled, scan, run)


def test_fp32_under_nonreentrant_checkpoint(scan):
    from torch.utils.checkpoint import checkpoint
    compiled = torch.compile(_block(scan), backend = "aot_eager", fullgraph = True, dynamic = True)
    _grads_match(compiled, scan, lambda fn, args: checkpoint(fn, *args, use_reentrant = False))


def test_no_gfx11_registers_no_callable(monkeypatch):
    # The registry lives for the process: without a gfx11 GPU an adapter must not pin its callable.
    import gc
    import weakref

    monkeypatch.setattr(B, "_GDN_FP32_FAULTS", [frozenset()])
    monkeypatch.setattr(B, "_rocm_fp32_fault_devices", lambda: frozenset())
    layer = torch.nn.Linear(2, 2)

    def scan(
        q,
        k,
        v,
        g = None,
        beta = None,
        **kwargs,
    ):
        return layer(v), None

    before = len(G._FP32_FNS)
    adapter = B._gdn_chunk_adapter(scan)
    assert len(G._FP32_FNS) == before
    alive = weakref.ref(layer)
    del adapter, scan, layer
    gc.collect()
    assert alive() is None


def test_fp32_first_self_check_uses_bf16_on_gfx11(monkeypatch):
    # fla's float32 kernels fault on gfx11: the first self-check checks bfloat16 there, float32 elsewhere.
    class Mixer:
        num_v_heads = num_k_heads = HEADS
        head_k_dim = head_v_dim = DIM

    class Hidden:
        shape = (2, 8, 4)
        dtype = torch.float32
        device = torch.device("cuda", 0)

    def dtype_of(make_inputs):
        cells = dict(zip(make_inputs.__code__.co_freevars, make_inputs.__closure__))
        return cells["dt"].cell_contents

    monkeypatch.setattr(B, "_GDN_FP32_FAULTS", [frozenset({0})])
    assert dtype_of(B._gdn_check_inputs(Mixer(), Hidden())) == torch.bfloat16
    monkeypatch.setattr(B, "_GDN_FP32_FAULTS", [frozenset({1})])
    assert dtype_of(B._gdn_check_inputs(Mixer(), Hidden())) == torch.float32
    monkeypatch.setattr(B, "_GDN_FP32_FAULTS", [frozenset({0})])
    Hidden.dtype = torch.bfloat16
    assert dtype_of(B._gdn_check_inputs(Mixer(), Hidden())) == torch.bfloat16
