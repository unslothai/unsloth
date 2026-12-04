# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Decoupled weight decay order of the bitsandbytes stand-in's Adam / AdamW / AdEMAMix (CPU): the weight is decayed
before the step, p * (1 - lr * wd) + step, as torch.optim.AdamW and bitsandbytes >= 0.51 (#2040);
UNSLOTH_BNB_DECAY_AFTER_STEP=1 keeps bitsandbytes 0.50's (p + step) * (1 - lr * wd). Routing an installed
bitsandbytes onto Unsloth's kernels picks the installed one's order (unsloth/optimizers/own_8bit.py)."""

import contextlib
import importlib
import importlib.util
import os
import sys
import types

import pytest

torch = pytest.importorskip("torch")

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENV = "UNSLOTH_BNB_DECAY_AFTER_STEP"


def _shim_optim():
    # the stand-in's plain torch path, without importing unsloth (or registering a bitsandbytes)
    name = "_unsloth_decay_order_optim"
    if name not in sys.modules:
        pkg = types.ModuleType(name)
        pkg.__path__ = [os.path.join(REPO, "unsloth", "bnb_shim", "bitsandbytes", "optim")]
        sys.modules[name] = pkg
    return (
        importlib.import_module(f"{name}._adam_torch"),
        importlib.import_module(f"{name}._lion_ademamix_torch"),
    )


def _data(n = 4096, steps = 10):
    gen = torch.Generator().manual_seed(0)
    p0 = torch.randn(n, generator = gen, dtype = torch.float64) * 0.5
    grads = [torch.randn(n, generator = gen, dtype = torch.float64) * 0.01 for _ in range(steps)]
    return p0, grads


def _adam_shim(p0, grads, lr, wd):
    A, _ = _shim_optim()
    p = p0.clone()
    s1, s2 = torch.zeros_like(p), torch.zeros_like(p)
    for t, g in enumerate(grads, 1):
        A.adam_32bit_torch(p, g, s1, s2, t, lr, 0.9, 0.999, 1e-8, wd, compute_dtype = torch.float64)
    return p


def _adamw_torch(p0, grads, lr, wd):
    p = torch.nn.Parameter(p0.clone())
    opt = torch.optim.AdamW(
        [p], lr = lr, betas = (0.9, 0.999), eps = 1e-8, weight_decay = wd, foreach = False
    )
    for g in grads:
        p.grad = g.clone()
        opt.step()
    return p.detach()


@pytest.mark.parametrize("lr, wd", [(0.1, 0.1), (1e-3, 0.01), (2e-4, 0.01)])
def test_adam_decays_before_the_step_like_torch_adamw(monkeypatch, lr, wd):
    p0, grads = _data()
    ref = _adamw_torch(p0, grads, lr, wd)
    monkeypatch.delenv(ENV, raising = False)
    first = _adam_shim(p0, grads, lr, wd)
    monkeypatch.setenv(ENV, "1")
    after = _adam_shim(p0, grads, lr, wd)
    # float64: decay first is torch.optim.AdamW (bitsandbytes rounds lr / betas to float32 first)
    assert (first - ref).abs().max().item() < 1e-6 * lr
    # decay after the step shrinks every step by lr * wd: about lr * lr * wd per step, 10 steps
    gap = (after - ref).abs().max().item()
    assert 0.5 * lr * lr * wd * len(grads) < gap < 1.5 * lr * lr * wd * len(grads), gap


def test_ademamix_decays_before_the_step(monkeypatch):
    _, L = _shim_optim()
    p0, grads = _data(steps = 5)
    n, lr, wd = p0.numel(), 0.1, 0.1
    runs = {}
    for after in (False, True):
        if after:
            monkeypatch.setenv(ENV, "1")
        else:
            monkeypatch.delenv(ENV, raising = False)
        p = p0.clone()
        s1, s2 = torch.zeros(2 * n, dtype = torch.float64), torch.zeros(n, dtype = torch.float64)
        for t, g in enumerate(grads, 1):
            L.ademamix_32bit_torch(
                p, g, s1, s2, t, lr, 0.9, 0.999, 0.9999, 5.0, 1e-8, wd, compute_dtype = torch.float64
            )
        runs[after] = p
    # AdEMAMix (Pagliardini et al.), bitsandbytes' bias corrections, fixed alpha / beta3
    p = p0.clone()
    m1, m2, nu = (torch.zeros(n, dtype = torch.float64) for _ in range(3))
    for t, g in enumerate(grads, 1):
        m1 = 0.9 * m1 + 0.1 * g
        m2 = 0.9999 * m2 + (1 - 0.9999) * g
        nu = 0.999 * nu + 0.001 * g * g
        p = p * (1 - lr * wd) - lr * (m1 / (1 - 0.9**t) + 5.0 * m2) / (
            (nu / (1 - 0.999**t)).sqrt() + 1e-8
        )
    assert (runs[False] - p).abs().max().item() < 1e-5
    assert (runs[True] - p).abs().max().item() > 1e-3


def _own_8bit(monkeypatch):
    spec = importlib.util.spec_from_file_location(
        "_unsloth_own_8bit_decay_order", os.path.join(REPO, "unsloth", "optimizers", "own_8bit.py")
    )
    own = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(own)
    monkeypatch.setattr(torch.cuda, "device", lambda device: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    # setenv first so the variable own_8bit sets is removed again after the test
    monkeypatch.setenv(ENV, "")
    monkeypatch.delenv(ENV)
    return own


def _bnb_32bit(after):
    def optimizer_update_32bit(optimizer_name, g, p, state1, beta1, eps, step, lr, state2 = None, beta2 = 0.0,
                               weight_decay = 0.0, **kwargs):  # fmt: skip
        state1.mul_(beta1).add_((1 - beta1) * g)
        state2.mul_(beta2).add_((1 - beta2) * g * g)
        c1, c2 = 1 - beta1**step, (1 - beta2**step) ** 0.5
        update = -lr * c2 / c1 * state1 / (state2.sqrt() + c2 * eps)
        if after:
            p.add_(update).mul_(1 - lr * weight_decay)
        else:
            p.mul_(1 - lr * weight_decay).add_(update)

    return optimizer_update_32bit


@pytest.mark.parametrize("after", [True, False], ids = ["bnb_0_50_order", "bnb_0_51_order"])
def test_routing_follows_the_installed_bitsandbytes_order(monkeypatch, after):
    own = _own_8bit(monkeypatch)
    own._ORIGINAL_32BIT[:] = [_bnb_32bit(after)]
    assert own.match_installed_decay_order(torch.device("cpu")) is True
    assert own._DECAY_ORDER == ["after" if after else "first"]
    assert os.environ.get(ENV) == ("1" if after else None)
    own._ORIGINAL_32BIT[:] = [_bnb_32bit(not after)]
    assert own.match_installed_decay_order(torch.device("cpu")) is True  # probed once per process
    assert own._DECAY_ORDER == ["after" if after else "first"]


def test_probe_state_is_float32_under_a_half_default_dtype(monkeypatch):
    own = _own_8bit(monkeypatch)
    seen = []
    fake = _bnb_32bit(True)

    def record(
        optimizer_name,
        g,
        p,
        state1,
        *args,
        state2 = None,
        **kwargs,
    ):
        seen.extend(t.dtype for t in (g, p, state1, state2))
        return fake(optimizer_name, g, p, state1, *args, state2 = state2, **kwargs)

    own._ORIGINAL_32BIT[:] = [record]
    torch.set_default_dtype(torch.bfloat16)
    try:
        assert own.match_installed_decay_order(torch.device("cpu")) is True
    finally:
        torch.set_default_dtype(torch.float32)
    assert seen == [torch.float32] * 4


def test_capture_or_oom_keeps_bitsandbytes_until_the_probe_runs(monkeypatch):
    own = _own_8bit(monkeypatch)
    own._ORIGINAL_32BIT[:] = [_bnb_32bit(False)]
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    assert (
        own.match_installed_decay_order(torch.device("cpu")) is False
    )  # bitsandbytes' own kernel this step
    assert own._DECAY_ORDER == [] and os.environ.get(ENV) is None  # nothing cached from a capture

    def oom(*args, **kwargs):
        raise torch.cuda.OutOfMemoryError("probe")

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    own._ORIGINAL_32BIT[:] = [oom]
    assert own.match_installed_decay_order(torch.device("cpu")) is False
    assert own._DECAY_ORDER == []
    own._ORIGINAL_32BIT[:] = [_bnb_32bit(False)]
    assert own.match_installed_decay_order(torch.device("cpu")) is True
    assert own._DECAY_ORDER == ["first"]


def test_unknown_order_never_routes(monkeypatch):
    own = _own_8bit(monkeypatch)

    def broken(*args, **kwargs):
        raise TypeError("unexpected signature")

    own._ORIGINAL_32BIT[:] = [broken]
    assert own.match_installed_decay_order(torch.device("cpu")) is False
    own._ORIGINAL_32BIT[:] = [_bnb_32bit(True)]
    assert (
        own.match_installed_decay_order(torch.device("cpu")) is False
    )  # cached: bitsandbytes' own kernels
    assert own._DECAY_ORDER == ["unknown"] and os.environ.get(ENV) is None


def test_fake_tensor_trace_retries_instead_of_caching(monkeypatch):
    # a first call under FakeTensorMode (torch.compile tracing) must not decide the order for the process
    from torch._subclasses.fake_tensor import FakeTensorMode

    own = _own_8bit(monkeypatch)
    own._ORIGINAL_32BIT[:] = [_bnb_32bit(True)]
    with FakeTensorMode():
        assert own.match_installed_decay_order(torch.device("cpu")) is False
    assert own._DECAY_ORDER == []
    assert own.match_installed_decay_order(torch.device("cpu")) is True
    assert own._DECAY_ORDER == ["after"]


@pytest.mark.parametrize("value", [float("nan"), float("inf"), 1.0, 0.3125])
def test_a_probe_result_of_neither_order_never_routes(monkeypatch, value):
    own = _own_8bit(monkeypatch)

    def odd(optimizer_name, g, p, *args, **kwargs):
        p.fill_(value)

    own._ORIGINAL_32BIT[:] = [odd]
    assert own.match_installed_decay_order(torch.device("cpu")) is False
    assert own._DECAY_ORDER == ["unknown"] and os.environ.get(ENV) is None


def test_explicit_env_wins_over_the_probe(monkeypatch):
    own = _own_8bit(monkeypatch)
    monkeypatch.setenv(ENV, "0")
    own._ORIGINAL_32BIT[:] = [_bnb_32bit(True)]
    assert own.match_installed_decay_order(torch.device("cpu")) is True
    assert os.environ[ENV] == "0"


def test_probe_resets_the_cached_kernel_order(monkeypatch):
    # the kernels read the order once per process; the probe result must reach launches made after it
    own = _own_8bit(monkeypatch)
    resets = []
    for name in (
        "unsloth.kernels.adam8bit_blockwise",
        "unsloth.optimizers.bf16_stochastic_rounding",
    ):
        monkeypatch.setitem(
            sys.modules,
            name,
            types.SimpleNamespace(reset_decay_order = lambda n = name: resets.append(n)),
        )
    own._ORIGINAL_32BIT[:] = [_bnb_32bit(True)]
    assert own.match_installed_decay_order(torch.device("cpu")) is True
    assert sorted(resets) == [
        "unsloth.kernels.adam8bit_blockwise",
        "unsloth.optimizers.bf16_stochastic_rounding",
    ]
