# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published
# by the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""State offload pin fallback and chunked-step gradient swaps; loaded from file so CPU cases need no GPU."""

import importlib.util
import os

import pytest
import torch
from real_accelerator import has_real_cuda

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_PATH = os.path.join(_ROOT, "unsloth", "optimizers", "state_offload.py")


def _module():
    spec = importlib.util.spec_from_file_location("_unsloth_state_offload_pin", _PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _PinFaults:
    """torch.empty whose pinned allocations fail on the listed call numbers (1-based)."""

    def __init__(
        self,
        fail_on,
        really_pin = False,
    ):
        self.real = torch.empty
        self.fail_on = set(fail_on)
        self.really_pin = really_pin  # CUDA tests: successful allocations are truly pinned
        self.calls = 0
        self.pinned = []  # tensors handed out as pinned (kept alive: identity checks)

    def __call__(
        self,
        *args,
        pin_memory = False,
        **kwargs,
    ):
        if not pin_memory:
            return self.real(*args, **kwargs)
        self.calls += 1
        if self.calls in self.fail_on:
            raise RuntimeError("CUDA error: out of memory (cudaHostAlloc)")
        out = self.real(*args, pin_memory = self.really_pin, **kwargs)
        self.pinned.append(out)
        return out

    def is_pinned(self, t):
        return any(t is x for x in self.pinned)


def _offloader(
    module,
    n,
    pin_memory = True,
):
    params = [torch.nn.Parameter(torch.zeros(4)) for _ in range(n)]
    optimizer = torch.optim.SGD(params, lr = 0.1)
    return module._StateOffloader(optimizer, pin_memory = pin_memory), params


def test_one_failed_pin_leaves_only_that_buffer_pageable(monkeypatch):
    module = _module()
    faults = _PinFaults(fail_on = [2])
    monkeypatch.setattr(torch, "empty", faults)
    offloader, params = _offloader(module, 3)
    buffers = [offloader._host_buffer(p, "exp_avg", torch.full((4,), 1.0)) for p in params]
    # The buffer allocated after the failure is still pinned; the preference is kept.
    assert [faults.is_pinned(b) for b in buffers] == [True, False, True]
    assert offloader.pin_memory is True
    assert offloader.pageable == {(params[1], "exp_avg"): 1}
    assert offloader.pin_failures == 1
    for b in buffers:
        assert torch.equal(b, torch.full((4,), 1.0))

    # The next offload retries the failed buffer's pin; it succeeds and the data is copied.
    again = offloader._host_buffer(params[1], "exp_avg", torch.full((4,), 2.0))
    assert faults.is_pinned(again) and torch.equal(again, torch.full((4,), 2.0))
    assert offloader.buffers[(params[1], "exp_avg")] is again
    assert offloader.pageable == {}
    calls = faults.calls
    assert offloader._host_buffer(params[0], "exp_avg", torch.zeros(4)) is buffers[0]
    assert faults.calls == calls


def test_a_buffer_that_never_pins_stops_retrying(monkeypatch):
    module = _module()
    faults = _PinFaults(fail_on = range(1, 100))
    monkeypatch.setattr(torch, "empty", faults)
    offloader, params = _offloader(module, 1)
    first = offloader._host_buffer(params[0], "exp_avg", torch.ones(4))
    for step in range(10):
        out = offloader._host_buffer(params[0], "exp_avg", torch.full((4,), float(step)))
        assert out is first and torch.equal(out, torch.full((4,), float(step)))
    assert faults.calls == module._PIN_ATTEMPTS
    assert offloader.pageable == {(params[0], "exp_avg"): module._PIN_ATTEMPTS}


def test_pageable_preference_never_pins(monkeypatch):
    module = _module()
    faults = _PinFaults(fail_on = [])
    monkeypatch.setattr(torch, "empty", faults)
    offloader, params = _offloader(module, 2, pin_memory = False)
    for _ in range(3):
        for p in params:
            offloader._host_buffer(p, "exp_avg", torch.ones(4))
    assert faults.calls == 0 and offloader.pageable == {} and offloader.pin_failures == 0


class _CountingParam(torch.nn.Parameter):
    writes = 0

    def __setattr__(self, name, value):
        if name == "grad":
            type(self).writes += 1
        super().__setattr__(name, value)


@pytest.mark.parametrize("n", [8, 64])
def test_chunked_step_grad_writes_are_linear(n):
    module = _module()
    torch.manual_seed(0)
    params = [_CountingParam(torch.randn(16)) for _ in range(n)]
    reference = [torch.nn.Parameter(p.detach().clone()) for p in params]
    grads = [torch.randn(16) for _ in range(n)]
    optimizer = torch.optim.AdamW(params, lr = 0.1)
    expected = torch.optim.AdamW(reference, lr = 0.1)
    # chunk_bytes = 1: every weight is its own chunk, the worst case for the gradient swaps.
    offloader = module._StateOffloader(optimizer, pin_memory = False, chunk_bytes = 1)
    for _ in range(2):
        for p, r, g in zip(params, reference, grads):
            p.grad = g.clone()
            r.grad = g.clone()
        _CountingParam.writes = 0
        offloader._step_chunks(optimizer, (), {})
        writes = _CountingParam.writes
        expected.step()
        assert all(p.grad is None for p in params)
        hidden_params, hidden_grads = offloader.hidden
        for p, g in zip(hidden_params, hidden_grads):
            p.grad = g
        offloader.hidden = None
        for p, r in zip(params, reference):
            assert torch.equal(p.detach(), r.detach())
        # Base wrote params x chunks (n * n) times; four writes per weight are enough.
        assert writes <= 4 * n, writes


needs_cuda = pytest.mark.skipif(not has_real_cuda(), reason = "needs CUDA")


@needs_cuda
def test_overlap_comes_back_after_a_transient_pin_failure(monkeypatch):
    """Inject one pin failure in the first offload: base serial for the rest of training, head
    overlaps again once the retry pins it. Same updates as the serial chunks either way."""
    spec = importlib.util.spec_from_file_location(
        "_unsloth_state_offload_overlap_tests",
        os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "test_optimizer_state_offload_overlap.py"
        ),
    )
    overlap_tests = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(overlap_tests)

    serial = overlap_tests._train(monkeypatch, "adamw_fused", overlap = False)
    faults = _PinFaults(fail_on = [2], really_pin = True)
    monkeypatch.setattr(torch, "empty", faults)
    overlap = overlap_tests._train(monkeypatch, "adamw_fused", overlap = True)
    monkeypatch.setattr(torch, "empty", faults.real)
    overlap_tests._assert_same(serial, overlap)
    offloader = overlap[2]
    assert offloader.pin_failures == 1 and offloader.pageable == {}
    assert offloader.pin_memory is True
    assert offloader.buffers and all(b.is_pinned() for b in offloader.buffers.values())
    # Step 1 creates the state, step 2 retries the pin; steps 3-5 overlap (ROCm stays serial).
    if overlap_tests._ENGAGES:
        assert offloader.overlapped_steps >= 3, offloader.overlapped_steps
    else:
        assert offloader.overlapped_steps == 0
