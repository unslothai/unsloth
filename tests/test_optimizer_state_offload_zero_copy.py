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

"""UNSLOTH_OFFLOAD_OPTIMIZER_STATE_ZERO_COPY: the step works on the mapped host state, same updates as the ring."""

import importlib.util
import io
import os

import pytest
import torch
from real_accelerator import has_real_cuda

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_PATH = os.path.join(_ROOT, "unsloth", "optimizers", "state_offload.py")

needs_cuda = pytest.mark.skipif(not has_real_cuda(), reason = "needs CUDA")
_ENGAGES = not getattr(torch.version, "hip", None)


def _n(count):
    return count if _ENGAGES else 0


def _module():
    spec = importlib.util.spec_from_file_location("_unsloth_state_offload_zero_copy", _PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _ReplacingMomentum(torch.optim.Optimizer):
    # Rebinds its state tensor every step instead of updating it in place.
    def __init__(
        self,
        params,
        lr = 1e-2,
    ):
        super().__init__(params, dict(lr = lr))

    @torch.no_grad()
    def step(self, closure = None):
        if closure is not None:
            with torch.enable_grad():
                closure()
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                if "m" not in state:
                    state["m"] = torch.zeros_like(p)
                state["m"] = state["m"] * 0.9 + p.grad
                p.add_(state["m"], alpha = -group["lr"])


_ReplacingMomentum.__module__ = "torch.optim._unsloth_test"


class _OwnStep(torch.optim.AdamW):
    # A step defined outside torch.optim: its kernels are unknown, so it keeps the ring.
    def step(self, closure = None):
        return super().step(closure)


def _factory(name):
    if name == "adamw":
        return lambda p: torch.optim.AdamW(p, lr = 1e-3, weight_decay = 0.01)
    if name == "adamw_fused":
        return lambda p: torch.optim.AdamW(p, lr = 1e-3, fused = True)
    if name == "adam_amsgrad":
        return lambda p: torch.optim.Adam(p, lr = 1e-3, amsgrad = True)
    if name == "replacing":
        return lambda p: _ReplacingMomentum(p)
    if name == "own_step":
        return lambda p: _OwnStep(p, lr = 1e-3)
    bnb = pytest.importorskip("bitsandbytes")
    if name == "adamw_8bit":
        return lambda p: bnb.optim.AdamW8bit(p, lr = 1e-3, min_8bit_size = 1024)
    raise KeyError(name)


def _train(
    monkeypatch,
    name,
    zero_copy,
    dtype = torch.float32,
    steps = 5,
    pin_memory = True,
    model_state = None,
    opt_state = None,
    start = 0,
):
    monkeypatch.setenv("UNSLOTH_OFFLOAD_OPTIMIZER_STATE_OVERLAP", "1")
    monkeypatch.setenv("UNSLOTH_OFFLOAD_OPTIMIZER_STATE_ZERO_COPY", "1" if zero_copy else "0")
    module = _module()
    torch.manual_seed(0)
    model = torch.nn.Sequential(
        torch.nn.Embedding(512, 256),
        torch.nn.Linear(256, 2048),
        torch.nn.GELU(),
        torch.nn.Linear(2048, 256),
        torch.nn.Linear(256, 512),
    ).to("cuda", dtype)
    if model_state is not None:
        model.load_state_dict(model_state)
    optimizer = _factory(name)(model.parameters())
    offloader = module.offload_optimizer_state(optimizer, chunk_bytes = 1, pin_memory = pin_memory)
    assert offloader is not None
    if opt_state is not None:
        optimizer.load_state_dict(opt_state)
    tokens = torch.randint(0, 512, (8, 32), device = "cuda")
    losses = []
    for step in range(start, start + steps):
        logits = model((tokens + step) % 512).float()
        loss = torch.nn.functional.cross_entropy(logits.view(-1, 512), tokens.view(-1))
        loss.backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none = True)
        losses.append(loss.item())
        # Between steps the state is the plain host buffers, never the device aliases.
        for state in optimizer.state.values():
            for value in state.values():
                if isinstance(value, torch.Tensor) and value.dim() > 0:
                    assert value.device.type == "cpu"
    return model, optimizer, offloader, losses


def _host_state(optimizer):
    out = []
    for state in optimizer.state.values():
        for key, value in sorted(state.items(), key = lambda kv: kv[0]):
            out.append(value.clone() if isinstance(value, torch.Tensor) else value)
    return out


def _assert_same(a, b):
    assert a[3] == b[3]
    for x, y in zip(a[0].parameters(), b[0].parameters()):
        assert torch.equal(x, y)
    sa, sb = _host_state(a[1]), _host_state(b[1])
    assert len(sa) == len(sb)
    for x, y in zip(sa, sb):
        if isinstance(x, torch.Tensor):
            assert x.dtype == y.dtype and x.device == y.device and torch.equal(x, y)
        else:
            assert x == y


@needs_cuda
@pytest.mark.parametrize("name", ["adamw", "adamw_fused", "adam_amsgrad", "replacing"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_zero_copy_matches_the_ring(monkeypatch, name, dtype):
    ring = _train(monkeypatch, name, zero_copy = False, dtype = dtype)
    zero = _train(monkeypatch, name, zero_copy = True, dtype = dtype)
    _assert_same(ring, zero)
    assert ring[2].zero_copy_steps == 0 and ring[2].overlapped_steps == _n(4)
    # Step 1 creates the state on the device; every later step runs on the mapped host state.
    assert zero[2].zero_copy_steps == _n(4)
    assert zero[2].overlapped_steps == 0


@needs_cuda
@pytest.mark.parametrize("name", ["own_step", "adamw_8bit"])
def test_steps_outside_torch_optim_keep_the_ring(monkeypatch, name):
    ring = _train(monkeypatch, name, zero_copy = False)
    zero = _train(monkeypatch, name, zero_copy = True)
    _assert_same(ring, zero)
    assert zero[2].zero_copy_steps == 0


@needs_cuda
def test_zero_copy_allocates_no_staging(monkeypatch):
    peaks = {}
    for zero_copy in (False, True):
        monkeypatch.setenv("UNSLOTH_OFFLOAD_OPTIMIZER_STATE_ZERO_COPY", "1" if zero_copy else "0")
        module = _module()
        torch.manual_seed(0)
        params = [torch.nn.Parameter(torch.randn(1 << 20, device = "cuda")) for _ in range(8)]
        optimizer = torch.optim.AdamW(params, lr = 1e-3, fused = True)
        offloader = module.offload_optimizer_state(optimizer, chunk_bytes = 17 << 20)
        for _ in range(3):
            for p in params:
                p.grad = torch.ones_like(p)
            torch.cuda.synchronize()
            base = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            optimizer.step()
            torch.cuda.synchronize()
            peaks[zero_copy] = torch.cuda.max_memory_allocated() - base
        assert offloader.zero_copy_steps == (_n(2) if zero_copy else 0)
        del optimizer, params, offloader
    assert peaks[False] >= 16 << 20  # the ring stages two weights' moments
    if _ENGAGES:
        assert peaks[True] == 0


@needs_cuda
def test_foreach_temporaries_stay_within_a_chunk(monkeypatch):
    # foreach AdamW allocates temporaries (sqrt of the second moments, ...) the size of what one call
    # steps, so the zero-copy step still goes chunk by chunk: never above the ring's peak.
    peaks = {}
    for zero_copy in (False, True):
        monkeypatch.setenv("UNSLOTH_OFFLOAD_OPTIMIZER_STATE_ZERO_COPY", "1" if zero_copy else "0")
        module = _module()
        torch.manual_seed(0)
        params = [torch.nn.Parameter(torch.randn(1 << 20, device = "cuda")) for _ in range(16)]
        optimizer = torch.optim.AdamW(params, lr = 1e-3, foreach = True)
        offloader = module.offload_optimizer_state(optimizer, chunk_bytes = 17 << 20)
        for _ in range(3):
            for p in params:
                p.grad = torch.ones_like(p)
            torch.cuda.synchronize()
            base = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            optimizer.step()
            torch.cuda.synchronize()
            peaks[zero_copy] = torch.cuda.max_memory_allocated() - base
        assert offloader.zero_copy_steps == (_n(2) if zero_copy else 0)
        del optimizer, params, offloader
    # 16 weights of 4 MiB: one unchunked foreach call would need at least 64 MiB of temporaries.
    assert peaks[True] <= peaks[False]
    assert peaks[True] < 64 << 20


@needs_cuda
def test_an_error_after_launched_work_synchronizes_the_host_state(monkeypatch):
    model, optimizer, offloader, _ = _train(monkeypatch, "adamw_fused", zero_copy = True, steps = 2)
    namespace = type(offloader).finish.__globals__
    synced = []
    real = namespace["_synchronize"]
    monkeypatch.setitem(
        namespace, "_synchronize", lambda device: (synced.append(device), real(device))
    )
    step = type(optimizer).step

    def launches_then_fails(self, *args, **kwargs):
        step(self, *args, **kwargs)  # kernels in flight on the mapped host state
        raise RuntimeError("boom")

    monkeypatch.setattr(type(optimizer), "step", launches_then_fails)
    x = torch.randint(0, 512, (8, 32), device = "cuda")
    torch.nn.functional.cross_entropy(model(x).view(-1, 512), x.view(-1)).backward()
    with pytest.raises(RuntimeError, match = "boom"):
        offloader._step_chunks(optimizer, (), {})
    monkeypatch.setattr(type(optimizer), "step", step)
    assert any(d.type == "cuda" for d in synced)


@needs_cuda
def test_resume_from_checkpoint_then_zero_copy(monkeypatch):
    model, optimizer, _, _ = _train(monkeypatch, "adamw_fused", zero_copy = True, steps = 3)
    buffer = io.BytesIO()
    torch.save(optimizer.state_dict(), buffer)
    buffer.seek(0)
    saved = torch.load(buffer, map_location = "cpu", weights_only = False)
    reference = {k: v.clone() for k, v in model.state_dict().items()}
    ring = _train(
        monkeypatch,
        "adamw_fused",
        zero_copy = False,
        steps = 2,
        model_state = reference,
        opt_state = saved,
        start = 3,
    )
    zero = _train(
        monkeypatch,
        "adamw_fused",
        zero_copy = True,
        steps = 2,
        model_state = reference,
        opt_state = saved,
        start = 3,
    )
    _assert_same(ring, zero)
    # Loaded state is host resident already, so the first resumed step is zero-copy too.
    assert zero[2].zero_copy_steps == _n(2)
    straight = _train(monkeypatch, "adamw_fused", zero_copy = False, steps = 5)
    for a, b in zip(straight[0].parameters(), zero[0].parameters()):
        assert torch.equal(a, b)


@needs_cuda
def test_pageable_host_memory_is_not_mapped(monkeypatch):
    ring = _train(monkeypatch, "adamw_fused", zero_copy = False, pin_memory = False)
    zero = _train(monkeypatch, "adamw_fused", zero_copy = True, pin_memory = False)
    _assert_same(ring, zero)
    assert zero[2].zero_copy_steps == 0


@needs_cuda
def test_rocm_is_not_mapped(monkeypatch):
    monkeypatch.setattr(torch.version, "hip", "6.4.0", raising = False)
    _, _, offloader, _ = _train(monkeypatch, "adamw_fused", zero_copy = True)
    assert offloader.zero_copy_steps == 0


@needs_cuda
def test_unmappable_memory_falls_back_to_the_ring(monkeypatch):
    monkeypatch.setenv("UNSLOTH_OFFLOAD_OPTIMIZER_STATE_ZERO_COPY", "1")
    module = _module()
    monkeypatch.setattr(module, "_device_alias", lambda host, device: None)
    torch.manual_seed(0)
    params = [torch.nn.Parameter(torch.randn(4096, device = "cuda")) for _ in range(4)]
    optimizer = torch.optim.AdamW(params, lr = 1e-3, fused = True)
    offloader = module.offload_optimizer_state(optimizer, chunk_bytes = 1)
    for _ in range(3):
        for p in params:
            p.grad = torch.ones_like(p)
        optimizer.step()
    assert offloader.zero_copy_steps == 0 and offloader.zero_copy_failed
    assert offloader.overlapped_steps == _n(2)


@needs_cuda
def test_error_inside_a_zero_copy_step_leaves_state_on_host(monkeypatch):
    model, optimizer, offloader, _ = _train(monkeypatch, "adamw_fused", zero_copy = True, steps = 2)
    step = type(optimizer).step

    def failing(self, *args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(type(optimizer), "step", failing)
    x = torch.randint(0, 512, (8, 32), device = "cuda")
    torch.nn.functional.cross_entropy(model(x).view(-1, 512), x.view(-1)).backward()
    grads = [p.grad for p in model.parameters()]
    with pytest.raises(RuntimeError, match = "boom"):
        offloader._step_chunks(optimizer, (), {})
    monkeypatch.setattr(type(optimizer), "step", step)
    assert all(p.grad is g for p, g in zip(model.parameters(), grads))
    for state in optimizer.state.values():
        for value in state.values():
            if isinstance(value, torch.Tensor):
                assert value.device.type == "cpu"
    assert not offloader.inside and offloader.zero_copy_steps == _n(1)


def _sr_run(
    monkeypatch,
    zero_copy,
    overlap,
    steps = 4,
):
    monkeypatch.setenv("UNSLOTH_OFFLOAD_OPTIMIZER_STATE_OVERLAP", "1" if overlap else "0")
    monkeypatch.setenv("UNSLOTH_OFFLOAD_OPTIMIZER_STATE_ZERO_COPY", "1" if zero_copy else "0")
    monkeypatch.delenv("UNSLOTH_BF16_STOCHASTIC_ROUNDING", raising = False)
    path = os.path.join(_ROOT, "unsloth", "optimizers", "bf16_stochastic_rounding.py")
    spec = importlib.util.spec_from_file_location("_unsloth_sr_zero_copy", path)
    sr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sr)
    module = _module()
    generator = torch.Generator(device = "cuda").manual_seed(0)
    # One trained weight: every step is a single chunk, the case the zero-copy path would take.
    params = [
        torch.nn.Parameter(
            (torch.randn((1024, 512), device = "cuda", generator = generator) * 0.05).to(torch.bfloat16)
        )
    ]
    optimizer = torch.optim.AdamW(params, lr = 1e-3, weight_decay = 0.01)
    offloader = module.offload_optimizer_state(optimizer, chunk_bytes = 1 << 20)
    assert sr.enable_bf16_stochastic_rounding(optimizer, verbose = False) == 1
    for _ in range(steps):
        for p in params:
            p.grad = (torch.randn(p.shape, device = "cuda", generator = generator) * 1e-3).to(
                torch.bfloat16
            )
        optimizer.step()
    torch.cuda.synchronize()
    return [p.detach().clone() for p in params], optimizer, offloader


@needs_cuda
@pytest.mark.parametrize("overlap", [False, True])
def test_stochastic_rounding_keeps_its_own_step(monkeypatch, overlap):
    p0, o0, _ = _sr_run(monkeypatch, zero_copy = False, overlap = overlap)
    p1, o1, off1 = _sr_run(monkeypatch, zero_copy = True, overlap = overlap)
    for a, b in zip(p0, p1):
        assert torch.equal(a, b)
    for a, b in zip(_host_state(o0), _host_state(o1)):
        assert torch.equal(a, b) if isinstance(a, torch.Tensor) else a == b
    assert off1.zero_copy_steps == 0


def test_zero_copy_env_parsing(monkeypatch):
    module = _module()
    for value, expected in (("1", True), ("on", True), ("0", False), ("", False), ("off", False)):
        monkeypatch.setenv("UNSLOTH_OFFLOAD_OPTIMIZER_STATE_ZERO_COPY", value)
        assert module._zero_copy_enabled() is expected
    monkeypatch.delenv("UNSLOTH_OFFLOAD_OPTIMIZER_STATE_ZERO_COPY")
    assert module._zero_copy_enabled() is False
