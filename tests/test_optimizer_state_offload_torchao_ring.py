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

"""Chunked optimizer state offload keeps torchao 8-bit's Triton step and stages packed state on the copy ring."""

import importlib.util
import os
import warnings

import pytest
import torch
from real_accelerator import has_real_cuda

torchao_optim = pytest.importorskip("torchao.optim")

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load(name, *parts):
    spec = importlib.util.spec_from_file_location(name, os.path.join(_ROOT, "unsloth", *parts))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _offload():
    return _load("_unsloth_state_offload_ring", "optimizers", "state_offload.py")


def test_chunked_step_keeps_the_fast_8bit_instance_step():
    module = _offload()
    fast = _load("_unsloth_torchao_fast_8bit_ring", "optimizers", "torchao_fast_8bit.py")
    p = torch.nn.Parameter(torch.randn(256, 256))
    optimizer = torchao_optim.AdamW8bit([p], lr = 0.01)
    assert fast.fast_torchao_8bit_step(optimizer)
    # accelerate swaps in a plain function wrapping the bound step while a GradScaler steps.
    bound = optimizer.step
    optimizer.step = lambda *args, **kwargs: bound(*args, **kwargs)
    step = module._unhooked_step(optimizer)
    # Not torchao's class step (which would skip the Triton kernel), nor the hooked wrapper.
    assert step is not getattr(type(optimizer).step, "__wrapped__", None)
    assert not getattr(step, "hooked", False)
    before = fast.STATS["torchao_steps"]
    p.grad = torch.randn_like(p)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        step(optimizer)
    # On CPU the instance step falls back to torchao's loop, counting it: the instance step ran.
    assert fast.STATS["torchao_steps"] == before + 1
    assert len(optimizer.state[p]) > 0


def test_chunked_step_keeps_the_row_chunked_4bit_instance_step(monkeypatch):
    module = _offload()
    chunk = _load("_unsloth_torchao_chunked_step_ring", "optimizers", "torchao_chunked_step.py")
    monkeypatch.setenv("UNSLOTH_TORCHAO_CHUNK_ELEMENTS", "4096")
    p = torch.nn.Parameter(torch.randn(256, 256))
    optimizer = torchao_optim.AdamW4bit([p], lr = 0.01)
    if not chunk.chunk_torchao_low_bit_step(optimizer):
        pytest.skip("this torchao has no row-chunkable 4-bit step")
    # accelerate swaps in a plain function wrapping the bound step while a GradScaler steps.
    bound = optimizer.step
    optimizer.step = lambda *args, **kwargs: bound(*args, **kwargs)
    step = module._unhooked_step(optimizer)
    assert step is not getattr(type(optimizer).step, "__wrapped__", None)
    assert not getattr(step, "hooked", False)
    before = chunk.STATS["chunked_params"]
    p.grad = torch.randn_like(p)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            step(optimizer)
        except (RuntimeError, NotImplementedError) as error:
            pytest.skip(f"torchao 4-bit cannot step on CPU here ({error})")
    assert chunk.STATS["chunked_params"] == before + 1  # the row-chunked instance step ran


def test_ring_stages_packed_state_by_its_inner_tensors(monkeypatch):
    module = _offload()
    params = [torch.nn.Parameter(torch.randn(256, 256)), torch.nn.Parameter(torch.randn(64))]
    optimizer = torchao_optim.AdamW8bit(params, lr = 0.01)
    for p in params:
        p.grad = torch.randn_like(p)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        optimizer.step()
    host = module._StateOffloader(optimizer, pin_memory = False)
    # As on a GPU run: the moments came from the device, torchao's step counter lives on the host.
    host.offload(device_of = lambda p, key, local: torch.device("cuda", 0) if key != "step" else None)
    host.pin_memory = True
    monkeypatch.setattr(module.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(module, "is_rocm_torch", lambda torch: False)
    found = host._ring_tensors(params)
    assert found is not None
    device, sizes = found
    assert device == torch.device("cuda", 0)
    packed, plain = params
    state = optimizer.state[packed]
    for key in ("exp_avg", "exp_avg_sq"):
        names, _ = state[key].__tensor_flatten__()
        entries = [t for t in sizes[packed] if isinstance(t[1], module._Inner) and t[1].key == key]
        assert sorted(t[1].name for t in entries) == sorted(names)
        for t in entries:
            assert t[2] is getattr(state[key], t[1].name)
            assert t[4] is state[key]
            assert t[3] % module._RING_ALIGN == 0
    # A small weight's state is plain float32: staged as is.
    assert {t[1] for t in sizes[plain]} == {"exp_avg", "exp_avg_sq"}


def _train(
    offload,
    fast,
    chunk_bytes = None,
    steps = 5,
):
    module = _offload()
    # The package module: its Triton kernels import siblings relatively.
    from unsloth.optimizers import torchao_fast_8bit as fast_8bit

    fast_8bit.STATS.update(fast_steps = 0, torchao_steps = 0)
    torch.manual_seed(0)
    model = torch.nn.Sequential(
        torch.nn.Linear(1024, 2048), torch.nn.GELU(), torch.nn.Linear(2048, 1024)
    ).cuda()
    optimizer = torchao_optim.AdamW8bit(model.parameters(), lr = 1e-3)
    hooked = fast and fast_8bit.fast_torchao_8bit_step(optimizer)
    offloader = None
    if offload:
        offloader = module.offload_optimizer_state(optimizer, chunk_bytes = chunk_bytes)
    x = torch.randn(64, 1024, device = "cuda")
    for step in range(steps):
        (model(x + step) ** 2).mean().backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none = True)
    return model, offloader, hooked, dict(fast_8bit.STATS)


@pytest.mark.skipif(not has_real_cuda(), reason = "needs CUDA")
@pytest.mark.parametrize("fast", [True, False])
def test_cuda_ring_offload_matches_on_device_torchao_8bit(fast):
    reference, _, _, ref_stats = _train(False, fast)
    # Every weight its own chunk: the ring stages the packed state of one while another steps.
    got, offloader, hooked, stats = _train(True, fast, chunk_bytes = 1 << 20)
    assert hooked == fast
    # The first step creates the state serially; every later one stages it on the ring.
    assert offloader.overlapped_steps == 4
    assert offloader.optimizer.state[got[0].weight]["exp_avg"].device.type == "cpu"
    for a, b in zip(reference.parameters(), got.parameters()):
        assert torch.equal(a, b)
    if fast and ref_stats["fast_steps"]:
        # Triton kernels available: every chunk call of the offloaded steps went through them (the
        # caller's own call per step finds no gradient left and counts as a torchao step).
        assert stats["fast_steps"] >= 4 * 4 and stats["torchao_steps"] <= 5
        # Its cached launch plans would hold the freed staging buffer (qmap views) until the next step.
        assert "_unsloth_torchao_fast_8bit_plans" not in vars(offloader.optimizer)
