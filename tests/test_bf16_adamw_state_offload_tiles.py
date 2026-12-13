# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""AdamWBF16 under UNSLOTH_OFFLOAD_OPTIMIZER_STATE steps a weight over the chunk cap in element ranges.

Each range draws the weight's own stochastic rounding stream from its element offset, so the ranged
step is bitwise identical to the whole-weight step, and the first step builds the FP32 moments on
the host instead of holding the whole weight's state on the device."""

import importlib.util
import os

import pytest
import torch
from real_accelerator import has_real_cuda

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_MODULES = {}

needs_cuda = pytest.mark.skipif(not has_real_cuda(), reason = "needs CUDA")


def _load(relative, name):
    # Loaded by path under the package name: the offloader treats unsloth.optimizers.* steps as
    # chunk-safe, and nothing else of the unsloth package is imported.
    if name not in _MODULES:
        spec = importlib.util.spec_from_file_location(name, os.path.join(_ROOT, *relative))
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _MODULES[name] = module
    return _MODULES[name]


def _offload():
    return _load(
        ("unsloth", "optimizers", "state_offload.py"), "unsloth.optimizers._tiles_state_offload"
    )


def _bf16():
    return _load(("unsloth", "optimizers", "bf16_adamw.py"), "unsloth.optimizers._tiles_bf16_adamw")


# The first weight is not a multiple of any range size below: its last range is ragged.
_SHAPES = [(8000, 513), (512, 256), (256,)]
_CPU_SHAPES = [(1000, 129), (64, 32), (16,)]


def _params(device, shapes = _SHAPES):
    g = torch.Generator().manual_seed(0)
    return [
        torch.nn.Parameter(torch.randn(s, generator = g).to(device = device, dtype = torch.bfloat16))
        for s in shapes
    ]


def _grads(
    step,
    device,
    shapes = _SHAPES,
):
    g = torch.Generator().manual_seed(100 + step)
    return [torch.randn(s, generator = g).to(device = device, dtype = torch.bfloat16) for s in shapes]


def _state(optimizer, params):
    return [
        (key, value.detach().cpu().clone())
        for p in params
        # Sorted: torch's load_state_dict reorders a weight's state keys.
        for key, value in sorted(optimizer.state[p].items())
    ]


def _assert_same(params_a, opt_a, params_b, opt_b):
    for a, b in zip(params_a, params_b):
        assert torch.equal(a.detach().cpu(), b.detach().cpu())
    sa, sb = _state(opt_a, params_a), _state(opt_b, params_b)
    assert [k for k, _ in sa] == [k for k, _ in sb]
    for (key, a), (_, b) in zip(sa, sb):
        assert a.dtype == b.dtype and torch.equal(a, b), key


def test_adamwbf16_declares_a_tileable_step():
    offload, bf16 = _offload(), _bf16()
    p = torch.nn.Parameter(torch.zeros(4, dtype = torch.bfloat16))
    assert offload._tileable_optimizer(bf16.AdamWBF16([p]))
    assert not offload._tileable_optimizer(torch.optim.SGD([torch.nn.Parameter(torch.zeros(4))]))
    view = p.detach().view(-1)[1:3]
    assert bf16._shard_offset(view) == 0
    view._unsloth_flat_offset = 1
    assert bf16._shard_offset(view) == 1


@pytest.mark.parametrize("bounds", [[1 << 16], [1000, 1 << 16], [1 << 12, 1 << 14, 100000]])
def test_cpu_ranges_match_the_whole_weight(bounds):
    # The offloader ranges CUDA weights only; its range machinery is device-neutral, so drive it on
    # CPU to check the views, their offsets and the per-range step / seed copies bit for bit.
    offload, bf16 = _offload(), _bf16()
    ref_params, got_params = _params("cpu", _CPU_SHAPES), _params("cpu", _CPU_SHAPES)
    ref = bf16.AdamWBF16(ref_params, lr = 1e-2, weight_decay = 0.01, seed = 11)
    got = bf16.AdamWBF16(got_params, lr = 1e-2, weight_decay = 0.01, seed = 11)
    offloader = offload._StateOffloader(got, pin_memory = False, chunk_bytes = 1)
    edges = [0] + bounds + [got_params[0].numel()]
    ranges = list(zip(edges[:-1], edges[1:]))
    for step in range(3):
        for params in (ref_params, got_params):
            for p, g in zip(params, _grads(step, "cpu", _CPU_SHAPES)):
                p.grad = g
        ref.step()
        if step == 0:
            # CPU weights keep the plain first-step state; CUDA ones get host buffers (below).
            offloader._initialize_on_host(got)
            # As offload() records host state that belongs to a device (here the host itself).
            for key in ("exp_avg", "exp_avg_sq"):
                offloader.buffers[(got_params[0], key)] = got.state[got_params[0]][key]
                offloader.offloaded[(got_params[0], key)] = torch.device("cpu")
        tiles = {
            got_params[0]: (ranges, [("exp_avg", torch.float32), ("exp_avg_sq", torch.float32)])
        }
        offloader._step_tiled(got, (), {}, got_params, tiles)
        _assert_same(ref_params, ref, got_params, got)
        assert set(got.state) == set(got_params)
        assert offloader.tiled_steps == step + 1


def _run(
    steps,
    offload,
    cap = 16 << 20,
    measure = False,
    stop = None,
    optimizer = None,
    params = None,
    start = 0,
):
    params = params if params is not None else _params("cuda")
    if optimizer is None:
        optimizer = _bf16().AdamWBF16(params, lr = 1e-2, weight_decay = 0.01, seed = 11)
    offloader = _offload().offload_optimizer_state(optimizer, chunk_bytes = cap) if offload else None
    peaks = []
    for step in range(start, steps):
        for p, g in zip(params, _grads(step, "cuda")):
            p.grad = g
        torch.cuda.synchronize()
        before = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        optimizer.step()
        torch.cuda.synchronize()
        peaks.append(torch.cuda.max_memory_allocated() - before)
        optimizer.zero_grad(set_to_none = True)
    return params, optimizer, offloader, peaks


@needs_cuda
@pytest.mark.parametrize("overlap", ["1", "0"])
@pytest.mark.parametrize("cap_mb", [9, 16, 24])
def test_ranges_match_the_unranged_step(monkeypatch, cap_mb, overlap):
    pytest.importorskip("triton")
    monkeypatch.setenv("UNSLOTH_OFFLOAD_OPTIMIZER_STATE_OVERLAP", overlap)
    ref_params, ref, _, _ = _run(4, offload = False)
    monkeypatch.setenv("UNSLOTH_OFFLOAD_OPTIMIZER_STATE_TILE", "0")
    whole_params, whole, whole_offloader, _ = _run(4, offload = True, cap = cap_mb << 20)
    monkeypatch.setenv("UNSLOTH_OFFLOAD_OPTIMIZER_STATE_TILE", "1")
    got_params, got, offloader, _ = _run(4, offload = True, cap = cap_mb << 20)
    assert whole_offloader.tiled_steps == 0
    assert offloader.tiled_steps == 4
    got_params[0].grad = torch.zeros_like(got_params[0])
    plan_ranges = offloader._tile_plan(got, got_params[:1])[got_params[0]][0]
    got_params[0].grad = None
    assert len(plan_ranges) > 1 and plan_ranges[-1][1] - plan_ranges[-1][0] != plan_ranges[0][1]
    _assert_same(ref_params, ref, whole_params, whole)
    _assert_same(ref_params, ref, got_params, got)
    assert set(got.state) == set(got_params)
    assert all(v.device.type == "cpu" for s in got.state.values() for v in s.values())
    assert all(e[0] in set(got_params) for e in offloader.buffers)
    sd = got.state_dict()
    assert sd["state"][0]["exp_avg"].shape == _SHAPES[0]
    assert sd["state"][0]["exp_avg"].dtype == torch.float32
    assert int(sd["state"][0]["step"]) == 4
    assert [int(sd["state"][i]["sr_seed"]) for i in range(3)] == [
        int(ref.state[p]["sr_seed"]) for p in ref_params
    ]


@needs_cuda
def test_resume_from_an_unranged_checkpoint_matches_an_uninterrupted_run(monkeypatch):
    pytest.importorskip("triton")
    monkeypatch.setenv("UNSLOTH_OFFLOAD_OPTIMIZER_STATE_OVERLAP", "1")
    ref_params, ref, _, _ = _run(5, offload = False)
    first_params, first, _, _ = _run(2, offload = False)
    saved = first.state_dict()
    weights = [p.detach().clone() for p in first_params]
    del first
    params = [torch.nn.Parameter(w) for w in weights]
    optimizer = _bf16().AdamWBF16(params, lr = 1e-2, weight_decay = 0.01, seed = 11)
    offloader = _offload().offload_optimizer_state(optimizer, chunk_bytes = 16 << 20)
    optimizer.load_state_dict(saved)
    _, _, _, _ = _run(5, offload = False, optimizer = optimizer, params = params, start = 2)
    assert offloader.tiled_steps == 3
    _assert_same(ref_params, ref, params, optimizer)


@needs_cuda
def test_ranged_steps_stage_no_more_than_the_cap(monkeypatch):
    pytest.importorskip("triton")
    monkeypatch.setenv("UNSLOTH_OFFLOAD_OPTIMIZER_STATE_OVERLAP", "1")
    cap = 16 << 20
    whole_state = 8 * 8000 * 513  # 32.8 MB of FP32 moments for the first weight alone
    _, _, offloader, peaks = _run(3, offload = True, cap = cap)
    assert offloader.tiled_steps == 3
    # The first step included: its moments are built on the host, not on the device.
    assert max(peaks) <= cap + (4 << 20), [p >> 20 for p in peaks]
    assert max(peaks) < whole_state
    monkeypatch.setenv("UNSLOTH_OFFLOAD_OPTIMIZER_STATE_TILE", "0")
    _, _, whole, peaks = _run(3, offload = True, cap = cap)
    assert whole.tiled_steps == 0
    assert min(peaks) >= whole_state
