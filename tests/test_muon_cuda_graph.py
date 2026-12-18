# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import copy
import importlib.util
import os

import pytest
import torch
from real_accelerator import has_real_cuda

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_spec = importlib.util.spec_from_file_location(
    "unsloth.optimizers.muon_graph_under_test",
    os.path.join(_ROOT, "unsloth", "optimizers", "muon.py"),
)
M = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(M)

_skip = pytest.mark.skipif(
    not has_real_cuda() or torch.version.hip is not None,
    reason = "CUDA graphs on NVIDIA GPUs",
)


def needs_cuda(fn):
    return pytest.mark.gpu(_skip(fn))


def _lora_shapes(layers = 2, r = 16):
    shapes = []
    for _ in range(layers):
        for out, inp in (
            (256, 128),
            (64, 128),
            (64, 128),
            (128, 256),
            (384, 128),
            (384, 128),
            (128, 384),
        ):
            shapes += [(r, inp), (out, r)]
    return shapes


_EXPERTS = [(8, 32, 64), (5, 32, 64), (32, 64), (64, 32), (3, 64, 32)]


def _params(shapes, dtype, device):
    g = torch.Generator().manual_seed(0)
    return [
        torch.nn.Parameter((torch.randn(s, generator = g, device = "cpu") * 0.02).to(dtype).to(device))
        for s in shapes
    ]


def _grads(params, step):
    g = torch.Generator().manual_seed(1000 + step)
    for p in params:
        p.grad = torch.randn(p.shape, generator = g, device = "cpu").to(p.dtype).to(p.device)


def _run(
    monkeypatch,
    shapes,
    dtype,
    graph,
    device = "cuda",
    steps = 6,
    reload_at = None,
    **kw,
):
    monkeypatch.setenv("UNSLOTH_MUON_CUDA_GRAPH", "1" if graph else "0")
    params = _params(shapes, dtype, device)
    opt = M.UnslothMuon([{"params": params, "use_muon": True}], lr = 0.02, **kw)
    for step in range(steps):
        for group in opt.param_groups:
            group["lr"] = 0.02 * (1 - step / 10)
        _grads(params, step)
        opt.step()
        if reload_at == step:
            opt.load_state_dict(copy.deepcopy(opt.state_dict()))
        opt.zero_grad(set_to_none = True)
    plans = opt.__dict__.get("_muon_graphs", {})
    return params, opt, sum(1 for p in plans.values() if p.graph is not None)


def _assert_same(a, oa, b, ob):
    for x, y in zip(a, b):
        assert torch.equal(x, y)
        assert torch.equal(oa.state[x]["momentum_buffer"], ob.state[y]["momentum_buffer"])


@needs_cuda
@pytest.mark.parametrize(
    "dtype, kw",
    [
        (torch.float32, {}),
        (torch.float32, {"weight_decay": 0.0}),
        (torch.float32, {"nesterov": False}),
        (torch.float32, {"ns_dtype": torch.float16}),
        (torch.float32, {"ns_dtype": torch.float32}),
    ],
)
def test_graph_step_is_bitwise_the_eager_step(monkeypatch, dtype, kw):
    a, oa, ca = _run(monkeypatch, _lora_shapes(), dtype, False, **kw)
    b, ob, cb = _run(monkeypatch, _lora_shapes(), dtype, True, **kw)
    assert ca == 0 and cb == 1
    _assert_same(a, oa, b, ob)


@needs_cuda
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_half_precision_weights_stay_eager(monkeypatch, dtype):
    a, oa, _ = _run(monkeypatch, _lora_shapes(1), dtype, False)
    b, ob, cb = _run(monkeypatch, _lora_shapes(1), dtype, True)
    assert cb == 0
    _assert_same(a, oa, b, ob)


@needs_cuda
@pytest.mark.parametrize("fail_at", [0, 1])
def test_failed_capture_finishes_the_step_like_eager(monkeypatch, fail_at):
    monkeypatch.setattr(M, "_GRAPH_SEGMENT_BYTES", 1 << 16)
    real = torch.cuda.graph
    calls = [0]

    def flaky(*args, **kwargs):
        calls[0] += 1
        if calls[0] == fail_at + 1:
            raise RuntimeError("injected capture failure")
        return real(*args, **kwargs)

    a, oa, _ = _run(monkeypatch, _lora_shapes(1), torch.float32, False)
    monkeypatch.setattr(M.torch.cuda, "graph", flaky)
    b, ob, cb = _run(monkeypatch, _lora_shapes(1), torch.float32, True)
    assert cb == 0 and calls[0] == fail_at + 1
    _assert_same(a, oa, b, ob)


@needs_cuda
def test_default_cuda_device_context_still_captures(monkeypatch):
    with torch.device("cuda"):
        a, oa, _ = _run(monkeypatch, _lora_shapes(1), torch.float32, False)
        b, ob, cb = _run(monkeypatch, _lora_shapes(1), torch.float32, True)
    assert cb == 1
    _assert_same(a, oa, b, ob)


@needs_cuda
@pytest.mark.parametrize(
    "stack_bytes, segment_bytes", [(None, None), (1 << 14, None), (None, 1 << 14)]
)
def test_graph_expert_stacks_and_segments(monkeypatch, stack_bytes, segment_bytes):
    if stack_bytes:
        monkeypatch.setattr(M, "_MAX_STACK_BYTES", stack_bytes)
    if segment_bytes:
        monkeypatch.setattr(M, "_GRAPH_SEGMENT_BYTES", segment_bytes)
    a, oa, _ = _run(monkeypatch, _EXPERTS, torch.float32, False)
    b, ob, cb = _run(monkeypatch, _EXPERTS, torch.float32, True)
    assert cb == 1
    if segment_bytes:
        plan = next(iter(ob.__dict__["_muon_graphs"].values()))
        assert len(plan.segments) > 1
    _assert_same(a, oa, b, ob)


@needs_cuda
def test_graph_recaptures_after_state_reload_and_bumps_versions(monkeypatch):
    a, oa, _ = _run(monkeypatch, _lora_shapes(1), torch.float32, False, reload_at = 2)
    b, ob, cb = _run(monkeypatch, _lora_shapes(1), torch.float32, True, reload_at = 2)
    assert cb == 1
    _assert_same(a, oa, b, ob)
    monkeypatch.setenv("UNSLOTH_MUON_CUDA_GRAPH", "1")
    params = _params(_lora_shapes(1), torch.float32, "cuda")
    opt = M.UnslothMuon([{"params": params, "use_muon": True}], lr = 0.02)
    versions = []
    for step in range(4):
        _grads(params, step)
        opt.step()
        versions.append(params[0]._version)
    assert all(x < y for x, y in zip(versions, versions[1:]))


@pytest.mark.gpu
@pytest.mark.skipif(
    not has_real_cuda() or torch.cuda.device_count() < 2 or torch.version.hip is not None,
    reason = "two NVIDIA GPUs",
)
def test_group_over_two_devices_stays_eager(monkeypatch):
    shapes = _lora_shapes(1)

    def run(graph):
        monkeypatch.setenv("UNSLOTH_MUON_CUDA_GRAPH", "1" if graph else "0")
        params = [
            p.to(f"cuda:{i % 2}") for i, p in enumerate(_params(shapes, torch.float32, "cpu"))
        ]
        params = [torch.nn.Parameter(p) for p in params]
        opt = M.UnslothMuon([{"params": params, "use_muon": True}], lr = 0.02)
        for step in range(3):
            _grads(params, step)
            opt.step()
        return params, opt

    a, oa = run(False)
    b, ob = run(True)
    assert not any(p.graph for p in ob.__dict__.get("_muon_graphs", {}).values())
    _assert_same(a, oa, b, ob)


@needs_cuda
def test_big_groups_stay_eager(monkeypatch):
    monkeypatch.setattr(M, "_GRAPH_MAX_TOTAL_BYTES", 1 << 10)
    _, _, captured = _run(monkeypatch, _lora_shapes(1), torch.float32, True)
    assert captured == 0


def test_cpu_never_builds_a_graph(monkeypatch):
    _, opt, captured = _run(
        monkeypatch, _lora_shapes(1), torch.float32, True, device = "cpu", steps = 3
    )
    assert captured == 0 and not opt.__dict__.get("_muon_graphs")


def test_capture_guard_asks_the_operands_device():
    # The caller captures on cuda:1 with cuda:0 selected: the guard must not admit a plan for cuda:1.
    import contextlib
    from types import SimpleNamespace
    from unittest import mock

    state = {"current": torch.device("cuda:0")}
    captured = torch.device("cuda:1")
    tensor = SimpleNamespace(
        device = captured, dtype = torch.float32, shape = (16, 64), data_ptr = lambda: 17
    )
    opt = SimpleNamespace(
        batched = True, distributed_ns = False, ns_dtype = torch.float32, ns_fp16_accumulate = False
    )
    group = {
        "weight_decay": 0.0,
        "ns_coefficients": (3.4445, -4.7750, 2.0315),
        "ns_steps": 5,
        "eps": 1e-7,
    }

    @contextlib.contextmanager
    def select(device):
        previous, state["current"] = state["current"], torch.device(device)
        try:
            yield
        finally:
            state["current"] = previous

    with (
        mock.patch.object(torch.cuda, "device", select),
        mock.patch.object(
            torch.cuda, "is_current_stream_capturing", lambda: state["current"] == captured
        ),
        mock.patch.object(M, "_graph_enabled", return_value = True),
        mock.patch.object(M, "_foreach_ok", return_value = True),
    ):
        assert not M.UnslothMuon._graph_step(opt, group, [tensor], [tensor], [tensor], 0.01)
    assert not opt.__dict__.get("_muon_graphs")


def test_compiled_step_has_no_setdefault_breaks(monkeypatch):
    # torch 2.4 Dynamo graph-breaks on dict.setdefault in the chunk layout (later versions trace it).
    import sys

    monkeypatch.setitem(sys.modules, M.__name__, M)
    torch._dynamo.reset()
    torch._dynamo.utils.counters.clear()
    model = torch.nn.Sequential(
        torch.nn.Linear(8, 4, bias = False), torch.nn.Linear(4, 8, bias = False)
    )
    opt = M.UnslothMuon(model.parameters(), lr = 0.02, weight_decay = 0.1)
    step = torch.compile(opt.step, backend = "aot_eager")
    for n in (4, 8):
        model(torch.randn(n, 8)).square().mean().backward()
        step()
        opt.zero_grad(set_to_none = True)
    breaks = dict(torch._dynamo.utils.counters["graph_break"])
    assert not [k for k in breaks if "setdefault" in k], breaks


def test_compiled_step_never_builds_the_reply_queue(monkeypatch):
    # The overlap queue only serves the row-shard path, which a compiled step skips; Dynamo on torch 2.10 / 2.11
    # fails fullgraph tracing its empty flush.
    monkeypatch.delenv("UNSLOTH_MUON_FSDP2_OVERLAP", raising = False)

    class Refused(list):
        def __init__(self, *args):
            raise AssertionError("compiled Muon step built the reply queue")

    model = torch.nn.Linear(16, 8, bias = False)
    opt = M.UnslothMuon(model.parameters(), lr = 0.02)
    model(torch.ones(4, 16)).square().mean().backward()
    monkeypatch.setattr(M, "_Deferred", Refused)
    monkeypatch.setattr(M, "_compiling", lambda: True)
    opt.step()


def test_compiled_step_fullgraph_with_default_overlap(monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, M.__name__, M)
    monkeypatch.delenv("UNSLOTH_MUON_FSDP2_OVERLAP", raising = False)
    torch._dynamo.reset()
    torch.manual_seed(554)
    model = torch.nn.Linear(16, 8, bias = False)
    opt = M.UnslothMuon(model.parameters(), lr = 0.02, ns_dtype = torch.float32)
    model(torch.ones(4, 16)).square().mean().backward()
    opt.step()
    reference = copy.deepcopy(model)
    ref_opt = M.UnslothMuon(reference.parameters(), lr = 0.02, ns_dtype = torch.float32)
    ref_opt.load_state_dict(opt.state_dict())
    try:
        step = torch.compile(opt.step, backend = "aot_eager", fullgraph = True)
        for n in (4, 8):
            for m, o in ((model, step), (reference, ref_opt.step)):
                m.zero_grad(set_to_none = True)
                m(torch.ones(n, 16)).square().mean().backward()
                o()
    except torch._dynamo.exc.Unsupported as exc:
        if "pop from empty list" in str(exc) or "_Deferred" in str(exc):
            raise
        pytest.skip(
            f"fullgraph Muon step unsupported on torch {torch.__version__}: {type(exc).__name__}"
        )
    finally:
        torch._dynamo.reset()
    torch.testing.assert_close(model.weight, reference.weight)


def _arms(shape, **kw):
    g = torch.Generator().manual_seed(173)
    initial = torch.randn(shape, generator = g).to("cuda")
    params = [torch.nn.Parameter(initial.clone()) for _ in range(2)]
    opts = [M.UnslothMuon([p], lr = 0.012, weight_decay = 0, **kw) for p in params]
    return params, opts, g


def _step_arms(
    monkeypatch,
    params,
    opts,
    g,
    step,
    context = None,
):
    import contextlib
    grad = torch.randn(params[0].shape, generator = g).to("cuda")
    for enabled, (p, opt) in enumerate(zip(params, opts)):
        monkeypatch.setenv("UNSLOTH_MUON_CUDA_GRAPH", str(enabled))
        p.grad = grad.clone()
        opt.param_groups[0]["lr"] = 0.012 / (1 + step)
        with context() if context is not None else contextlib.nullcontext():
            opt.step()


def _plan(opt):
    (plan,) = opt.__dict__["_muon_graphs"].values()
    return plan


def _same(params, opts):
    torch.cuda.synchronize()
    assert torch.equal(*params)
    assert torch.equal(*(o.state[p]["momentum_buffer"] for p, o in zip(params, opts)))


@needs_cuda
def test_cublas_workspace_clear_recaptures(monkeypatch):
    params, opts, g = _arms((640, 4096))
    for step in range(3):
        _step_arms(monkeypatch, params, opts, g, step)
    first = _plan(opts[1])
    assert first.graph is True
    _same(params, opts)
    # Inductor's CUDA graph trees free the cuBLAS workspaces around each recording.
    torch._C._cuda_clearCublasWorkspaces()
    torch.cuda.empty_cache()
    junk = [torch.full((1 << 22,), float("nan"), device = "cuda") for _ in range(16)]
    for step in range(3, 6):
        _step_arms(monkeypatch, params, opts, g, step)
    assert _plan(opts[1]) is not first and _plan(opts[1]).graph is True
    assert all(torch.isnan(j).all() for j in junk)
    _same(params, opts)


@needs_cuda
def test_capture_end_failure_restores_the_stream(monkeypatch):
    params, opts, g = _arms((16, 64))
    _step_arms(monkeypatch, params, opts, g, 0)
    before = torch.cuda.current_stream()
    real = torch.cuda.CUDAGraph.capture_end
    hits = []

    def fail(graph):
        real(graph)
        hits.append(True)
        raise RuntimeError("injected capture_end error")

    monkeypatch.setattr(torch.cuda.CUDAGraph, "capture_end", fail)
    try:
        _step_arms(monkeypatch, params, opts, g, 1)
        restored = torch.cuda.current_stream() == before
    finally:
        torch.cuda.set_stream(before)
    assert hits and restored
    _same(params, opts)


@needs_cuda
def test_capture_oom_releases_the_plan(monkeypatch):
    params, opts, g = _arms((16, 64))
    _step_arms(monkeypatch, params, opts, g, 0)
    before = torch.cuda.current_stream()

    def oom(*args, **kwargs):
        raise torch.cuda.OutOfMemoryError("injected")

    monkeypatch.setattr(M.torch.cuda, "graph", oom)
    monkeypatch.setenv("UNSLOTH_MUON_CUDA_GRAPH", "1")
    params[1].grad = torch.randn_like(params[1])
    with pytest.raises(torch.cuda.OutOfMemoryError):
        opts[1].step()
    plan = _plan(opts[1])
    assert plan.failed and plan.buffer is None and plan.segments is None
    assert torch.cuda.current_stream() == before


@needs_cuda
def test_autocast_steps_match_eager(monkeypatch):
    params, opts, g = _arms((32, 256), ns_dtype = torch.float32)
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    for step in range(5):
        context = (lambda: torch.autocast("cuda", dtype = dtype)) if step >= 3 else None
        _step_arms(monkeypatch, params, opts, g, step, context)
    _same(params, opts)


@pytest.mark.gpu
@pytest.mark.skipif(
    not has_real_cuda() or torch.cuda.device_count() < 2 or torch.version.hip is not None,
    reason = "two NVIDIA GPUs",
)
def test_step_inside_a_capture_on_another_device(monkeypatch):
    g = torch.Generator().manual_seed(5)
    initial = torch.randn((16, 64), generator = g).to("cuda:1")
    params = [torch.nn.Parameter(initial.clone()) for _ in range(2)]
    opts = [M.UnslothMuon([p], lr = 0.012, weight_decay = 0) for p in params]
    grad = torch.randn((16, 64), generator = g).to("cuda:1")
    for enabled, (p, opt) in enumerate(zip(params, opts)):
        monkeypatch.setenv("UNSLOTH_MUON_CUDA_GRAPH", str(enabled))
        p.grad = grad.clone()
        opt.step()
    grad = torch.randn((16, 64), generator = g).to("cuda:1")
    for enabled, (p, opt) in enumerate(zip(params, opts)):
        monkeypatch.setenv("UNSLOTH_MUON_CUDA_GRAPH", str(enabled))
        p.grad = grad.clone()
        with torch.cuda.device(1):
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                with torch.cuda.device(0):
                    opt.step()
            graph.replay()
        torch.cuda.synchronize(1)
    assert torch.equal(*params)


def test_workspace_clear_bumps_every_loaded_copy(monkeypatch):
    # The package's copy is often imported before this one (by path): a clear must reach both.
    calls = []
    monkeypatch.setattr(
        torch._C, "_cuda_clearCublasWorkspaces", lambda: calls.append(1), raising = False
    )
    copies = []
    for name in ("first", "second"):
        spec = importlib.util.spec_from_file_location(
            f"unsloth.optimizers.muon_copy_{name}", _spec.origin
        )
        copy_ = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(copy_)
        copies.append(copy_)
    before = [c._WORKSPACE_EPOCH for c in copies]
    torch._C._cuda_clearCublasWorkspaces()
    assert calls == [1]
    assert [c._WORKSPACE_EPOCH for c in copies] == [b + 1 for b in before]
