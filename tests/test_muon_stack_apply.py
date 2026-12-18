# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

# Eager Muon stacks of LoRA-sized weights: one unbind for the stack views and one cast of the update to the weight
# dtype (UNSLOTH_MUON_STACK_APPLY). The weights must match the per-weight path bit for bit.

import importlib.util
import os
import sys

import pytest
import torch

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_OPT = os.path.join(_ROOT, "unsloth", "optimizers")


def _load(name, filename):
    spec = importlib.util.spec_from_file_location(name, os.path.join(_OPT, filename))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


M = _load("unsloth.optimizers.muon_stack_apply_under_test", "muon.py")
COEFFS = M.DEFAULT_NS_COEFFICIENTS

# LoRA A (r, in) and B (out, r) factors of a few layers, a square weight and a 3-D expert stack.
_LORA = [(8, 48), (96, 8), (8, 48), (48, 8), (8, 96), (48, 8)] * 3
_SHAPES = _LORA + [(32, 32), (4, 24, 40)]
_DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def _params(
    device,
    dtype = torch.float32,
    shapes = _SHAPES,
    seed = 1,
):
    g = torch.Generator().manual_seed(seed)
    return [
        torch.nn.Parameter((torch.randn(s, generator = g) * 0.1).to(device = device, dtype = dtype))
        for s in shapes
    ]


def _grads(params, step):
    g = torch.Generator().manual_seed(100 + step)
    return [torch.randn(p.shape, generator = g).to(device = p.device, dtype = p.dtype) for p in params]


def _run(
    monkeypatch,
    device,
    on,
    steps = 4,
    weight_decay = 0.1,
    nesterov = True,
    dtype = torch.float32,
):
    monkeypatch.setenv(M._STACK_APPLY_ENV, "1" if on else "0")
    # CUDA graphs would take the float32 step past the eager stacks under test.
    monkeypatch.setenv(M._GRAPH_ENV, "0")
    # CPU keeps its production skip (no cast, unbind only): a CPU add of a bfloat16 operand into float32 may round
    # differently from the float32 add (1 ulp on Windows), and the CPU never casts.
    if device != "cpu":
        monkeypatch.setattr(M, "_STACK_CAST_SKIP_DEVICES", ())
    for k in M._STACK_APPLY_CALLS:
        M._STACK_APPLY_CALLS[k] = 0
    params = _params(device, dtype)
    opt = M.UnslothMuon(
        [{"params": params, "use_muon": True}],
        lr = 0.02,
        weight_decay = weight_decay,
        nesterov = nesterov,
        ns_dtype = torch.bfloat16,
    )
    for step in range(steps):
        for p, g in zip(params, _grads(params, step)):
            p.grad = g
        opt.step()
    calls = dict(M._STACK_APPLY_CALLS)
    return [p.detach().clone() for p in params], opt, calls


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("weight_decay", [0.0, 0.1])
@pytest.mark.parametrize("nesterov", [True, False])
def test_stack_apply_matches_per_weight_path(monkeypatch, device, weight_decay, nesterov):
    base, base_opt, base_calls = _run(
        monkeypatch, device, False, weight_decay = weight_decay, nesterov = nesterov
    )
    head, head_opt, head_calls = _run(
        monkeypatch, device, True, weight_decay = weight_decay, nesterov = nesterov
    )
    assert base_calls == {"cast": 0, "unbind": 0}
    # The new path ran: casts on mixed-dtype stacks off CPU, unbind on whole 2-D stacks.
    assert head_calls["unbind"] > 0, head_calls
    assert (head_calls["cast"] > 0) == (device != "cpu"), head_calls
    for b, h in zip(base, head):
        assert torch.equal(b, h), (b - h).abs().max()
    for pb, ph in zip(base_opt.param_groups[0]["params"], head_opt.param_groups[0]["params"]):
        assert torch.equal(
            base_opt.state[pb]["momentum_buffer"], head_opt.state[ph]["momentum_buffer"]
        )


@pytest.mark.parametrize("device", _DEVICES)
def test_stack_apply_skips_same_dtype_and_cpu(monkeypatch, device):
    # bfloat16 weights already match the bfloat16 update: no cast.
    _, _, calls = _run(monkeypatch, device, True, steps = 1, dtype = torch.bfloat16)
    assert calls["cast"] == 0
    monkeypatch.setattr(M, "_STACK_CAST_SKIP_DEVICES", ("cpu",))
    chunk = [(p, p, None, p, 0) for p in _params("cpu")[:2]]
    O = torch.zeros(2, 8, 48, dtype = torch.bfloat16)
    assert not M._stack_cast_ok(chunk, O, torch.device("cpu"), {})


def _ns64(x, steps = 5):
    a, b, c = COEFFS
    y = x.double()
    tall = y.shape[0] > y.shape[1]
    y = y.T if tall else y
    y = y / y.norm().clamp(min = 1e-7)
    for _ in range(steps):
        A = y @ y.T
        y = a * y + (b * A + c * A @ A) @ y
    return y.T if tall else y


@pytest.mark.parametrize("device", _DEVICES)
def test_stack_apply_matches_fp64_oracle(monkeypatch, device):
    lr = 0.02
    params = _params(device, shapes = _LORA)
    start = [p.detach().double().cpu() for p in params]
    grads = _grads(params, 0)
    monkeypatch.setenv(M._STACK_APPLY_ENV, "1")
    monkeypatch.setenv(M._GRAPH_ENV, "0")
    monkeypatch.setattr(M, "_STACK_CAST_SKIP_DEVICES", ())
    opt = M.UnslothMuon(
        [{"params": params, "use_muon": True}], lr = lr, weight_decay = 0.0, ns_dtype = torch.bfloat16
    )
    for p, g in zip(params, grads):
        p.grad = g
    opt.step()
    momentum = opt.param_groups[0]["momentum"]
    adjust = opt.param_groups[0]["adjust_lr_fn"]
    worst = 0.0
    for p, p0, g in zip(params, start, grads):
        g = g.double().cpu()
        buf = g * (1 - momentum)
        update = g.lerp(buf, momentum)
        want = p0 - M._adjust_lr(lr, adjust, p.shape) * _ns64(update)
        delta = p.detach().double().cpu() - p0
        rel = ((delta - (want - p0)).norm() / (want - p0).norm()).item()
        worst = max(worst, rel)
    # bfloat16 Newton-Schulz: about 1e-2 relative error against the float64 iteration.
    assert worst < 5e-2, worst


@pytest.mark.skipif(not hasattr(torch.optim, "Muon"), reason = "torch < 2.9 has no Muon")
@pytest.mark.parametrize("device", _DEVICES)
def test_stack_apply_matches_torch_muon(monkeypatch, device):
    shapes = [s for s in _LORA]
    ours = _params(device, shapes = shapes)
    ref = _params(device, shapes = shapes)
    monkeypatch.setenv(M._STACK_APPLY_ENV, "1")
    monkeypatch.setenv(M._GRAPH_ENV, "0")
    monkeypatch.setattr(M, "_STACK_CAST_SKIP_DEVICES", ())
    opt = M.UnslothMuon(
        [{"params": ours, "use_muon": True}],
        lr = 0.02,
        weight_decay = 0.1,
        ns_dtype = torch.bfloat16,
        adjust_lr_fn = "original",
    )
    torch_opt = torch.optim.Muon(ref, lr = 0.02, weight_decay = 0.1, adjust_lr_fn = "original")
    for step in range(3):
        for a, b, g in zip(ours, ref, _grads(ours, step)):
            a.grad = g.clone()
            b.grad = g.clone()
        opt.step()
        torch_opt.step()
    for a, b, p0 in zip(ours, ref, _params(device, shapes = shapes)):
        moved = (b.detach() - p0).norm()
        assert ((a.detach() - b.detach()).norm() / moved).item() < 5e-2


@pytest.mark.parametrize(
    "dtype, ns_dtype",
    [
        (torch.float16, torch.bfloat16),
        (torch.bfloat16, torch.float32),
        (torch.float16, torch.float32),
    ],
)
def test_stack_apply_never_rounds_the_update(monkeypatch, dtype, ns_dtype):
    # A cast that is not exact (narrowing, or bfloat16 into float16) would round the update before the add.
    monkeypatch.setattr(M, "_STACK_CAST_SKIP_DEVICES", ())
    monkeypatch.setenv(M._GRAPH_ENV, "0")
    out = []
    for on in (False, True):
        monkeypatch.setenv(M._STACK_APPLY_ENV, "1" if on else "0")
        for k in M._STACK_APPLY_CALLS:
            M._STACK_APPLY_CALLS[k] = 0
        params = _params("cpu", dtype, shapes = _LORA)
        opt = M.UnslothMuon(
            [{"params": params, "use_muon": True}], lr = 0.02, weight_decay = 0.1, ns_dtype = ns_dtype
        )
        for step in range(3):
            for p, g in zip(params, _grads(params, step)):
                p.grad = g
            opt.step()
        assert M._STACK_APPLY_CALLS["cast"] == 0
        out.append([p.detach().clone() for p in params])
    for b, h in zip(*out):
        assert torch.equal(b, h)


def test_stack_apply_cast_out_of_memory_keeps_the_step(monkeypatch):
    monkeypatch.setattr(M, "_STACK_CAST_SKIP_DEVICES", ())
    base, _, _ = _run(monkeypatch, "cpu", False, steps = 2)
    to = torch.Tensor.to

    def failing_to(self, *args, **kwargs):
        if "memory_format" in kwargs:
            raise torch.cuda.OutOfMemoryError("stack cast")
        return to(self, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "to", failing_to)
    head, _, calls = _run(monkeypatch, "cpu", True, steps = 2)
    monkeypatch.setattr(torch.Tensor, "to", to)
    assert calls["cast"] > 0, calls
    for b, h in zip(base, head):
        assert torch.equal(b, h)
