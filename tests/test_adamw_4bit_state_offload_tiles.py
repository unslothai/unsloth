# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""AdamW4bit under UNSLOTH_OFFLOAD_OPTIMIZER_STATE steps a float32-state weight over the chunk cap in element
ranges (embedding_32bit embeddings, sizes 4-bit state cannot take), bitwise identical to the whole-weight step:
each range rounds with its weight's seed position and its own flat offset. 4-bit weights stay whole."""

import importlib.util
import os

import pytest
import torch
from real_accelerator import has_real_cuda

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_MODULES = {}

needs_cuda = pytest.mark.skipif(not has_real_cuda(), reason = "needs CUDA")


def _load(relative, name):
    # Loaded by path under the package name: the offloader treats unsloth.optimizers.* steps as chunk-safe,
    # and the CPU tests import nothing else of the unsloth package.
    if name not in _MODULES:
        spec = importlib.util.spec_from_file_location(name, os.path.join(_ROOT, *relative))
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _MODULES[name] = module
    return _MODULES[name]


def _offload():
    return _load(
        ("unsloth", "optimizers", "state_offload.py"), "unsloth.optimizers._tiles4_state_offload"
    )


def _a4():
    return _load(
        ("unsloth", "optimizers", "adamw_4bit.py"), "unsloth.optimizers._tiles4_adamw_4bit"
    )


# [0]: float32 state by group (embedding_32bit), ranged; [1]: 4-bit, whole; [2]: float32 by size (129 columns);
# [3]: small. The weights after the ranged one check that their seed positions do not move.
_CPU_SHAPES = [(1000, 129), (256, 256), (300, 129), (64,)]


def _params(
    device,
    shapes,
    dtype = torch.bfloat16,
):
    g = torch.Generator().manual_seed(0)
    return [
        torch.nn.Parameter(torch.randn(s, generator = g).to(device = device, dtype = dtype))
        for s in shapes
    ]


def _grads(
    step,
    device,
    shapes,
    dtype = torch.bfloat16,
):
    g = torch.Generator().manual_seed(100 + step)
    return [torch.randn(s, generator = g).to(device = device, dtype = dtype) for s in shapes]


def _optimizer(A, params, **kwargs):
    groups = [
        {"params": params[:1], "optim_bits": 32},
        {"params": params[1:], "weight_decay": 0.0},
    ]
    return A.AdamW4bit(groups, lr = 1e-2, weight_decay = 0.01, **kwargs)


def _assert_same(params_a, opt_a, params_b, opt_b):
    for a, b in zip(params_a, params_b):
        assert torch.equal(a.detach().cpu(), b.detach().cpu())
    for a, b in zip(params_a, params_b):
        sa, sb = opt_a.state[a], opt_b.state[b]
        assert sorted(sa) == sorted(sb)
        for key in sa:
            x, y = sa[key].detach().cpu(), sb[key].detach().cpu()
            assert x.dtype == y.dtype and x.shape == y.shape and torch.equal(x, y), key


def test_trainer_subclass_keeps_the_tileable_step():
    # optim = "adamw_4bit_unsloth" builds AdamW4bitFromTrainer: torch hooks step onto the instance's own class,
    # which must not hide the parent's declaration. A fresh module load, so this subclass is hooked first.
    offload = _offload()
    A = _load(
        ("unsloth", "optimizers", "adamw_4bit.py"), "unsloth.optimizers._tiles4_adamw_4bit_trainer"
    )
    opt = A.AdamW4bitFromTrainer([torch.nn.Parameter(torch.zeros(4))])
    assert "step" in vars(A.AdamW4bitFromTrainer) and getattr(
        A.AdamW4bitFromTrainer.step, "hooked", False
    )
    assert offload._tileable_optimizer(opt)
    # A subclass with its own step is still judged by that step.

    class Own(A.AdamW4bit):
        def step(self, closure = None):
            return super().step(closure)

    assert not offload._tileable_optimizer(Own([torch.nn.Parameter(torch.zeros(4))]))


def test_adamw4bit_declares_float32_ranges():
    offload, A = _offload(), _a4()
    params = _params("cpu", _CPU_SHAPES)
    opt = _optimizer(A, params)
    assert offload._tileable_optimizer(opt)
    groups = {p: g for g in opt.param_groups for p in g["params"]}
    f32 = [("exp_avg", torch.float32), ("exp_avg_sq", torch.float32)]
    assert opt._unsloth_tile_state(params[0], groups[params[0]]) == f32
    assert (
        opt._unsloth_tile_state(params[1], groups[params[1]]) is None
    )  # 4-bit: scales span the weight
    assert opt._unsloth_tile_state(params[2], groups[params[2]]) == f32


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("bounds", [[1 << 16], [1000, 1 << 16], [1 << 12, 1 << 14, 100000]])
def test_cpu_ranges_match_the_whole_weight(bounds, dtype):
    # The offloader ranges CUDA weights only; its range machinery is device-neutral, so drive it on CPU to check
    # the views, their offsets, seed positions and per-range step copies bit for bit (bfloat16 rounds by them).
    offload, A = _offload(), _a4()
    ref_params, got_params = _params("cpu", _CPU_SHAPES, dtype), _params("cpu", _CPU_SHAPES, dtype)
    ref, got = _optimizer(A, ref_params), _optimizer(A, got_params)
    offloader = offload._StateOffloader(got, pin_memory = False, chunk_bytes = 1)
    edges = [0] + bounds + [got_params[0].numel()]
    ranges = list(zip(edges[:-1], edges[1:]))
    f32 = [("exp_avg", torch.float32), ("exp_avg_sq", torch.float32)]
    for step in range(4):
        for params in (ref_params, got_params):
            for p, g in zip(params, _grads(step, "cpu", _CPU_SHAPES, dtype)):
                p.grad = g
        ref.step()
        if step == 0:
            # CPU state is built in place; on CUDA the first ranged step writes host buffers (CUDA test below).
            got.step()
            for p in (got_params[0], got_params[2]):
                for key in ("exp_avg", "exp_avg_sq"):
                    offloader.buffers[(p, key)] = got.state[p][key]
                    offloader.offloaded[(p, key)] = torch.device("cpu")
        else:
            third = [(0, 1 << 14), (1 << 14, got_params[2].numel())]
            tiles = {got_params[0]: (ranges, f32), got_params[2]: (third, f32)}
            offloader._step_tiled(got, (), {}, got_params, tiles)
            assert offloader.tiled_steps == step
        _assert_same(ref_params, ref, got_params, got)
        assert set(got.state) == set(got_params)
        assert "m_codes" in got.state[got_params[1]] and "exp_avg" in got.state[got_params[0]]


def _run(
    steps,
    cap,
    offload,
    tile = "1",
    monkeypatch = None,
):
    from unsloth.optimizers.adamw_4bit import AdamW4bit
    from unsloth.optimizers.state_offload import offload_optimizer_state

    monkeypatch.setenv("UNSLOTH_OFFLOAD_OPTIMIZER_STATE_TILE", tile)
    shapes = [(8000, 513), (512, 256), (256,)]
    # bfloat16 takes the Triton rounding kernel on sm80+ only; float32 keeps a T4 on the kernels too.
    dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float32
    params = _params("cuda", shapes, dtype)
    groups = [{"params": params[:1], "optim_bits": 32}, {"params": params[1:]}]
    opt = AdamW4bit(groups, lr = 1e-2, weight_decay = 0.01)
    offloader = offload_optimizer_state(opt, chunk_bytes = cap) if offload else None
    peaks = []
    for step in range(steps):
        for p, g in zip(params, _grads(step, "cuda", shapes, dtype)):
            p.grad = g
        torch.cuda.synchronize()
        before = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        opt.step()
        torch.cuda.synchronize()
        peaks.append(torch.cuda.max_memory_allocated() - before)
        opt.zero_grad(set_to_none = True)
    return params, opt, offloader, peaks


@needs_cuda
def test_cuda_ranges_match_and_bound_the_staged_state(monkeypatch):
    pytest.importorskip("triton")
    cap = 16 << 20
    whole_state = 8 * 8000 * 513  # 32.8 MB of float32 moments for the first weight alone
    ref_params, ref, _, _ = _run(4, cap, offload = False, monkeypatch = monkeypatch)
    whole_params, whole, whole_off, whole_peaks = _run(4, cap, True, "0", monkeypatch)
    got_params, got, offloader, peaks = _run(4, cap, True, "1", monkeypatch)
    assert whole_off.tiled_steps == 0 and offloader.tiled_steps == 4
    _assert_same(ref_params, ref, whole_params, whole)
    _assert_same(ref_params, ref, got_params, got)
    assert set(got.state) == set(got_params)
    assert min(whole_peaks) >= whole_state
    # The first step included: its ranges' moments are built range by range.
    assert max(peaks) <= cap + (4 << 20) and max(peaks) < whole_state, [p >> 20 for p in peaks]
