# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""UNSLOTH_CPU_OPTIMIZER_STEP: final gradients go through one pinned ring, not a pinned buffer per weight; updates stay
bitwise those of the per-weight buffers."""

import importlib.util
import pathlib
import sys
import types

import pytest
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
PATH = ROOT / "unsloth" / "optimizers" / "cpu_offload_step.py"


def _load():
    pkg = types.ModuleType("_g428_opt")
    pkg.__path__ = [str(PATH.parent)]
    sys.modules.setdefault("_g428_opt", pkg)
    spec = importlib.util.spec_from_file_location("_g428_opt.cpu_offload_step", PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    assert pathlib.Path(module.__file__).resolve() == PATH.resolve()
    return module


_ROCM = bool(getattr(torch.version, "hip", None))
cuda = pytest.mark.skipif(
    not torch.cuda.is_available() or _ROCM, reason = "needs CUDA (the CPU step refuses ROCm)"
)


def _zoo_or_skip():
    try:
        from unsloth_zoo.cpu import stochastic_rounding as zoo
    except ModuleNotFoundError as exc:
        if exc.name not in (
            "unsloth_zoo",
            "unsloth_zoo.cpu",
            "unsloth_zoo.cpu.stochastic_rounding",
        ):
            raise
        pytest.skip(f"unsloth_zoo without the CPU stochastic rounding step ({exc})")
    if not hasattr(zoo, "_slice_size"):
        pytest.skip("unsloth_zoo older than #3001")


def test_grad_ring_never_pins_more_than_the_weights(monkeypatch):
    monkeypatch.delenv("UNSLOTH_CPU_OPTIMIZER_STEP_GA_STAGE_MB", raising = False)
    m = _load()
    n = 1 << 20
    assert m._ring_numel([n], at_most_total = True) == n
    assert m._ring_numel([n, n // 2], at_most_total = True) == n + n // 2
    assert m._ring_numel([n] * 64, at_most_total = True) == 8 * n
    assert m._ring_numel([n]) == 2 * n  # the accumulation ring keeps two in flight
    monkeypatch.setenv("UNSLOTH_CPU_OPTIMIZER_STEP_GA_STAGE_MB", "8")
    assert m._ring_numel([n], at_most_total = True) == 4 * n


WIDTH, LAYERS = 1024, 4


def _model(seed = 0):
    torch.manual_seed(seed)
    layers = []
    for _ in range(LAYERS):
        layers += [torch.nn.Linear(WIDTH, WIDTH, bias = False), torch.nn.Tanh()]
    return torch.nn.Sequential(*layers).to("cuda", torch.bfloat16)


def _batches(n):
    g = torch.Generator().manual_seed(1)
    return [
        (
            torch.randn(16, WIDTH, generator = g).to("cuda", torch.bfloat16),
            torch.randn(16, WIDTH, generator = g).to("cuda", torch.bfloat16),
        )
        for _ in range(n)
    ]


def _count_pins(monkeypatch, m):
    pinned = []
    real = m._pinned

    def counting(shape, dtype):
        out = real(shape, dtype)
        pinned.append(out.numel() * out.element_size())
        return out

    monkeypatch.setattr(m, "_pinned", counting)
    return pinned


def _train(
    m,
    steps,
    clip = 0.0,
    ga = 1,
    accumulate = False,
    accumulator_dtype = None,
):
    model = _model()
    opt = torch.optim.AdamW(model.parameters(), lr = 1e-3, betas = (0.9, 0.99), fused = True)
    final = {"v": True}
    wrapper = m.CpuOptimizerStep(
        opt,
        max_grad_norm = clip,
        is_final = lambda: final["v"],
        model = model,
        threads = 2,
        seed = 11,
        accumulate = accumulate,
        accumulator_dtype = accumulator_dtype,
    )
    data = _batches(steps * ga)
    for s in range(steps):
        for k in range(ga):
            final["v"] = k == ga - 1
            x, y = data[s * ga + k]
            (torch.nn.functional.mse_loss(model(x).float(), y.float()) / ga).backward()
        if clip > 0:
            wrapper.flush(clip)
        opt.step()
        opt.zero_grad(set_to_none = True)
    torch.cuda.synchronize()
    return model, wrapper


def _same(a, b):
    return torch.equal(a.detach().view(torch.int16), b.detach().view(torch.int16))


@cuda
@pytest.mark.gpu
@pytest.mark.parametrize("clip", [0.0, 0.5], ids = ["unclipped", "clipped"])
def test_final_gradients_pin_no_buffer_per_weight(monkeypatch, clip):
    _zoo_or_skip()
    monkeypatch.delenv("UNSLOTH_CPU_OPTIMIZER_STEP_GRAD_RING", raising = False)
    monkeypatch.delenv("UNSLOTH_CPU_OPTIMIZER_STEP_GA_STAGE_MB", raising = False)
    m = _load()
    pinned = _count_pins(monkeypatch, m)
    _, wrapper = _train(m, 4, clip = clip)
    engine = wrapper.engine
    assert len(wrapper.owned) == LAYERS and engine.updates == 4 * LAYERS
    masters = sum(s.master.numel() * s.master.element_size() for s in engine.slots.values())
    # Masters + a ring of two weights (+ a float per weight); a buffer per weight would double the masters.
    assert sum(pinned) <= masters * 3 // 2 + 64 * LAYERS, (sum(pinned), masters)
    assert all(s.grad is None for s in engine.slots.values())
    wrapper.close()


@cuda
@pytest.mark.gpu
def test_float32_accumulation_pins_no_gradient_buffer(monkeypatch):
    _zoo_or_skip()
    monkeypatch.delenv("UNSLOTH_CPU_OPTIMIZER_STEP_GA_STAGE_MB", raising = False)
    m = _load()
    pinned = _count_pins(monkeypatch, m)
    _, wrapper = _train(m, 2, ga = 2, accumulate = True, accumulator_dtype = torch.float32)
    engine = wrapper.engine
    assert engine.acc_dtype == torch.float32 and engine.acc_steps == 2 * LAYERS
    masters = sum(s.master.numel() * s.master.element_size() for s in engine.slots.values())
    assert sum(pinned) <= masters * 3 // 2 + 64 * LAYERS, (sum(pinned), masters)
    wrapper.close()


@cuda
@pytest.mark.gpu
@pytest.mark.parametrize("clip", [0.0, 0.5], ids = ["unclipped", "clipped"])
@pytest.mark.parametrize("ga", [1, 3], ids = ["ga1", "ga3"])
@pytest.mark.parametrize("tight", [False, True], ids = ["ring", "one_weight_ring"])
def test_ring_updates_are_bitwise_the_per_weight_buffers(monkeypatch, clip, ga, tight):
    _zoo_or_skip()
    m = _load()
    monkeypatch.setenv("UNSLOTH_CPU_OPTIMIZER_STEP_GRAD_RING", "0")
    monkeypatch.delenv("UNSLOTH_CPU_OPTIMIZER_STEP_GA_STAGE_MB", raising = False)
    ref, ref_wrapper = _train(m, 5, clip = clip, ga = ga)
    assert ref_wrapper.engine._grad_ring is None
    assert all(s.grad is not None for s in ref_wrapper.engine.slots.values())
    ref_wrapper.close()

    monkeypatch.setenv("UNSLOTH_CPU_OPTIMIZER_STEP_GRAD_RING", "1")
    if tight:  # every take waits for the previous weight's step
        monkeypatch.setenv("UNSLOTH_CPU_OPTIMIZER_STEP_GA_STAGE_MB", "1")
    takes = []
    model, wrapper = None, None
    real_take = m._Ring.take

    def counting_take(self, n):
        takes.append(n)
        return real_take(self, n)

    monkeypatch.setattr(m._Ring, "take", counting_take)
    model, wrapper = _train(m, 5, clip = clip, ga = ga)
    engine = wrapper.engine
    assert engine._grad_ring is not None
    if tight:
        assert engine._grad_ring.size == WIDTH * WIDTH
    assert len(takes) == 5 * LAYERS
    for a, b in zip(model.parameters(), ref.parameters()):
        assert _same(a, b)
    for s, r in zip(engine.slots.values(), ref_wrapper.engine.slots.values()):
        assert torch.equal(s.exp_avg, r.exp_avg) and torch.equal(s.exp_avg_sq, r.exp_avg_sq)
    wrapper.close()


@cuda
@pytest.mark.gpu
def test_ring_step_error_frees_its_region(monkeypatch):
    _zoo_or_skip()
    monkeypatch.delenv("UNSLOTH_CPU_OPTIMIZER_STEP_GA_STAGE_MB", raising = False)
    m = _load()
    engine = m.CpuStepEngine(threads = 1)
    p = torch.nn.Parameter(torch.randn(8192, device = "cuda", dtype = torch.bfloat16))
    engine.enable_grad_ring(sizes = [p.numel()])
    hp = dict(lr = 1e-3, beta1 = 0.9, beta2 = 0.99, eps = 1e-8, weight_decay = 0.0)
    calls = {"n": 0}
    real = engine._step_grad

    def failing(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("boom")
        return real(*args, **kwargs)

    engine._step_grad = failing
    handle = engine.step_async([p], [torch.randn(8192, device = "cuda", dtype = torch.bfloat16)], hp)
    with pytest.raises(RuntimeError, match = "boom"):
        handle.wait()
    assert not engine._grad_ring.live
    for _ in range(4):
        engine.step_async([p], [torch.randn(8192, device = "cuda", dtype = torch.bfloat16)], hp).wait()
    assert engine.updates == 4 and engine.slots[id(p)].grad is None
    engine.close()
