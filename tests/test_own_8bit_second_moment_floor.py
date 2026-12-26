# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""8-bit AdamW / AdEMAMix: a weight whose gradient stops must not jump far beyond the learning rate."""

import importlib.util
import os
import sys

import pytest

torch = pytest.importorskip("torch")

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LR = 1e-3


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, os.path.join(REPO, rel))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


own = _load("_unsloth_own_8bit_floor", "unsloth/optimizers/own_8bit.py")


def _maps():
    functional = pytest.importorskip("bitsandbytes.functional")
    return [functional.create_dynamic_map(signed = signed).float() for signed in (True, False)]


def _grad(step, dtype = torch.float32):
    first = torch.randn(16, 256, generator = torch.Generator().manual_seed(0)) * 1e-2
    return (first if step == 1 else torch.zeros_like(first)).to(dtype)


def _shim_steps(
    name,
    steps,
    floor,
    state = None,
    lift = False,
):
    """The torch steps of Unsloth's bitsandbytes stand-in, with bitsandbytes' CUDA encoding."""
    q1, q2 = _maps()
    p = torch.zeros(16, 256)
    if state is None:
        many = 2 if name == "ademamix" else 1
        state = [
            torch.full((many, 16, 256) if many == 2 else (16, 256), 127, dtype = torch.uint8),
            torch.zeros(16, 256, dtype = torch.uint8),
            torch.zeros((2, 16) if many == 2 else 16),
            torch.zeros(16),
        ]
        zero = int((q1 == 0).nonzero()[0])
        state[0].fill_(zero)
    s1, s2, a1, a2 = state
    if lift:
        own.lift_zero_second_moment(s1, s2, q1)
    largest = 0.0
    if name == "adam":
        module = _load("_shim_adam", "unsloth/bnb_shim/bitsandbytes/optim/_adam_torch.py")
        step_fn, extra = module.adam_8bit_blockwise_torch, ()
    else:
        package = os.path.join(REPO, "unsloth/bnb_shim/bitsandbytes/optim")
        if "_shim_optim" not in sys.modules:
            import types
            sys.modules["_shim_optim"] = types.ModuleType("_shim_optim")
            sys.modules["_shim_optim"].__path__ = [package]
        import importlib

        module = importlib.import_module("_shim_optim._lion_ademamix_torch")
        step_fn, extra = module.ademamix_8bit_blockwise_torch, (0.9999, 5.0)
    for step in steps:
        before = p.clone()
        step_fn(
            p, _grad(step), s1, s2, q1, q2, a1, a2, step, LR, 0.9, 0.999, *extra, 1e-8, 0.0,
            v_floor = floor,
        )  # fmt: skip
        largest = max(largest, (p - before).abs().max().item())
    return largest, state


@pytest.mark.parametrize("name", ["adam", "ademamix"])
def test_a_weight_whose_gradient_stops_does_not_jump(name):
    limit = (1.1 if name == "adam" else 7) * LR  # AdEMAMix adds alpha = 5 times the slow average
    assert _shim_steps(name, range(1, 6), False)[0] > 0.1
    assert _shim_steps(name, range(1, 6), True)[0] < limit
    # A checkpoint from before the floor holds the zeros: they are lifted once.
    _, saved = _shim_steps(name, [1], False)
    assert _shim_steps(name, range(2, 6), True, [t.clone() for t in saved])[0] > 0.1
    assert _shim_steps(name, range(2, 6), True, saved, lift = True)[0] < limit


def test_every_weight_is_floored_unless_switched_off(monkeypatch):
    p = torch.nn.Parameter(torch.zeros(4))
    monkeypatch.delenv("UNSLOTH_8BIT_SECOND_MOMENT_FLOOR", raising = False)
    assert own.v_floor(p)
    monkeypatch.setenv("UNSLOTH_8BIT_SECOND_MOMENT_FLOOR", "0")
    assert not own.v_floor(p)
    q1 = _maps()[0]
    s1, s2 = torch.full((4,), 255, dtype = torch.uint8), torch.zeros(4, dtype = torch.uint8)
    own.lift_zero_second_moment(s1, s2, q1)
    assert not s2.any()
    own._mark_v_floor(p)
    assert own.v_floor(p)


def test_zeros_from_a_checkpoint_are_lifted_before_the_first_step():
    bnb = pytest.importorskip("bitsandbytes")
    p = torch.nn.Parameter(torch.zeros(16, 256))
    opt = bnb.optim.AdamW8bit([p], lr = LR, weight_decay = 0.0)
    q1, q2 = _maps()
    zero = int((q1 == 0).nonzero()[0])
    codes = torch.full((16, 256), zero, dtype = torch.uint8)
    codes[0] = 200
    opt.state[p] = dict(
        step = 1, state1 = codes, state2 = torch.zeros(16, 256, dtype = torch.uint8), qmap1 = q1, qmap2 = q2,
        absmax1 = torch.ones(16), absmax2 = torch.ones(16),
    )  # fmt: skip
    assert own.lift_loaded_zeros(opt) and own.lift_loaded_zeros(opt)
    assert not own.lift_loaded_zeros(bnb.optim.Lion8bit([p], lr = LR))
    seen = []
    opt.register_step_pre_hook(lambda *a: seen.append(opt.state[p]["state2"].clone()))
    p.grad = None
    opt.step()
    assert len(seen) == 1 and (seen[0][0] == 1).all() and not seen[0][1:].any()


def test_a_step_on_another_kernel_is_lifted_too():
    q1, q2 = _maps()
    calls = []

    def update(optimizer_name, g, p, state1, state2, beta1, beta2, beta3, alpha, eps, step, lr, qmap1, qmap2,
               absmax1, absmax2, weight_decay = 0.0, gnorm_scale = 1.0, skip_zeros = False):  # fmt: skip
        calls.append(optimizer_name)
        state1.fill_(200)
        state2.zero_()

    routed = own._route_8bit_blockwise(update)
    for name, floored in (("adam", True), ("lamb", False)):
        s1, s2 = (torch.zeros(512, dtype = torch.uint8) for _ in range(2))
        routed(name, torch.zeros(512), torch.zeros(512), s1, s2, 0.9, 0.999, 0.0, 0.0, 1e-8, 1, LR, q1, q2,
               torch.zeros(2), torch.zeros(2), skip_zeros = True)  # fmt: skip
        assert bool(s2.any()) is floored, name
    assert calls == ["adam", "lamb"]


def test_the_hook_goes_after_its_one_use():
    bnb = pytest.importorskip("bitsandbytes")
    p = torch.nn.Parameter(torch.zeros(4))
    opt = bnb.optim.AdamW8bit([p], lr = LR)
    assert own.lift_loaded_zeros(opt)
    opt.step()
    assert not opt._optimizer_step_pre_hooks
    opt.step()
