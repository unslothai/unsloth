# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""accelerate's AcceleratedOptimizer under a GradScaler (fp16 training) saves the inner optimizer's step at prepare()
and puts it back after every step. transformers 5 creates the scheduler after prepare(), so the step hooks the
Trainer's create_scheduler installs (torchao 8-bit / 4-bit Triton steps, chunked step) were dropped on the first
step and torchao's own step ran instead. create_scheduler now points accelerate's saved step at the hook. CPU only."""

import importlib.util
import os
import types

import pytest

torch = pytest.importorskip("torch")
accelerate_optimizer = pytest.importorskip("accelerate.optimizer")

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SR = os.path.join(REPO, "unsloth", "optimizers", "bf16_stochastic_rounding.py")


def _load():
    spec = importlib.util.spec_from_file_location("_unsloth_sr_grad_scaler_test", SR)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _Scaled:
    """The two attributes accelerate's AcceleratedOptimizer keeps under a GradScaler, and its restore after step()."""

    def __init__(self, optimizer):
        self.optimizer = optimizer
        self.param_groups = optimizer.param_groups
        self._accelerate_step_called = False
        self._optimizer_original_step_method = self.optimizer.step
        self._optimizer_patched_step_method = accelerate_optimizer.patch_optimizer_step(
            self, self.optimizer.step
        )

    def step(self):
        self.optimizer.step = self._optimizer_patched_step_method
        self.optimizer.step()
        self.optimizer.step = self._optimizer_original_step_method


def _hook(optimizer, calls):
    raw = type(optimizer).step

    def step(self, closure = None):
        calls.append("hook")
        return raw(self, closure)

    optimizer.step = types.MethodType(step, optimizer)


def _run(refresh):
    sr = _load()
    p = torch.nn.Parameter(torch.ones(4))
    inner = torch.optim.AdamW([p], lr = 0.1)
    wrapper = _Scaled(inner)  # prepare() before the scheduler, as transformers 5 orders it
    calls = []
    _hook(inner, calls)  # what create_scheduler installs
    if refresh:
        sr._refresh_accelerate_saved_step(wrapper)
    for _ in range(3):
        p.grad = torch.ones(4)
        wrapper.step()
    return calls, inner, wrapper, p


def test_hook_dropped_without_refresh():
    calls, inner, _, _ = _run(False)
    # the first step runs the patched copy of the step saved at prepare(): the hook never runs
    assert calls == []
    assert "step" in vars(inner) and inner.step.__func__ is not None


def test_refresh_keeps_the_hook_on_every_step():
    calls, inner, wrapper, p = _run(True)
    assert calls == ["hook"] * 3
    assert wrapper._optimizer_original_step_method == inner.step
    assert wrapper._accelerate_step_called
    assert not torch.equal(p.detach(), torch.ones(4))


def test_refresh_is_a_no_op_without_a_scaler_or_a_new_hook():
    sr = _load()
    p = torch.nn.Parameter(torch.ones(4))
    inner = torch.optim.AdamW([p], lr = 0.1)
    plain = types.SimpleNamespace(optimizer = inner, param_groups = inner.param_groups)
    sr._refresh_accelerate_saved_step(plain)  # no scaler: nothing saved, nothing to point
    assert not hasattr(plain, "_optimizer_original_step_method")
    wrapper = _Scaled(inner)
    patched = wrapper._optimizer_patched_step_method
    sr._refresh_accelerate_saved_step(wrapper)  # no hook installed since prepare(): unchanged
    assert wrapper._optimizer_patched_step_method is patched
    sr._refresh_accelerate_saved_step(inner)  # a bare optimizer: nothing to do
