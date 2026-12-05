# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import copy
import importlib.util
import os

import pytest
import torch

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_spec = importlib.util.spec_from_file_location(
    "unsloth.optimizers.muon_graph_under_test", os.path.join(_ROOT, "unsloth", "optimizers", "muon.py")
)
M = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(M)

needs_cuda = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None, reason = "CUDA graphs on NVIDIA GPUs"
)


def _lora_shapes(layers = 2, r = 16):
    shapes = []
    for _ in range(layers):
        for out, inp in ((256, 128), (64, 128), (64, 128), (128, 256), (384, 128), (384, 128), (128, 384)):
            shapes += [(r, inp), (out, r)]
    return shapes


_EXPERTS = [(8, 32, 64), (5, 32, 64), (32, 64), (64, 32), (3, 64, 32)]


def _params(shapes, dtype, device):
    g = torch.Generator().manual_seed(0)
    return [
        torch.nn.Parameter((torch.randn(s, generator = g) * 0.02).to(dtype).to(device)) for s in shapes
    ]


def _grads(params, step):
    g = torch.Generator().manual_seed(1000 + step)
    for p in params:
        # A new tensor every step, as backward after zero_grad(set_to_none = True) makes.
        p.grad = torch.randn(p.shape, generator = g).to(p.dtype).to(p.device)


def _run(monkeypatch, shapes, dtype, graph, device = "cuda", steps = 6, reload_at = None, **kw):
    monkeypatch.setenv("UNSLOTH_MUON_CUDA_GRAPH", "1" if graph else "0")
    params = _params(shapes, dtype, device)
    opt = M.UnslothMuon([{"params": params, "use_muon": True}], lr = 0.02, **kw)
    for step in range(steps):
        for group in opt.param_groups:
            group["lr"] = 0.02 * (1 - step / 10)  # the schedule moves the learning rate every step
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
        (torch.bfloat16, {}),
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
@pytest.mark.parametrize("stack_bytes, segment_bytes", [(None, None), (1 << 14, None), (None, 1 << 14)])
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


@needs_cuda
def test_big_groups_stay_eager(monkeypatch):
    monkeypatch.setattr(M, "_GRAPH_MAX_TOTAL_BYTES", 1 << 10)
    _, _, captured = _run(monkeypatch, _lora_shapes(1), torch.float32, True)
    assert captured == 0


def test_cpu_never_builds_a_graph(monkeypatch):
    _, opt, captured = _run(monkeypatch, _lora_shapes(1), torch.float32, True, device = "cpu", steps = 3)
    assert captured == 0 and not opt.__dict__.get("_muon_graphs")
