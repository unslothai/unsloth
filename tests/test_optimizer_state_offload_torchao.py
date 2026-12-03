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

"""UNSLOTH_OFFLOAD_OPTIMIZER_STATE keeps torchao's packed 8-bit / 4-bit Adam state packed on the host."""

import importlib.util
import io
import os
import warnings

import pytest
import torch
from real_accelerator import has_real_cuda

torchao_optim = pytest.importorskip("torchao.optim")

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_PATH = os.path.join(_ROOT, "unsloth", "optimizers", "state_offload.py")
_CLASSES = ("AdamW8bit", "AdamW4bit")


def _module():
    spec = importlib.util.spec_from_file_location("_unsloth_state_offload", _PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _packed_bytes(value):
    names, _ = value.__tensor_flatten__()
    return sum(getattr(value, n).numel() * getattr(value, n).element_size() for n in names)


def _trajectory(
    name,
    offload,
    steps = 3,
):
    module = _module()
    torch.manual_seed(5)
    p = torch.nn.Parameter(torch.randn(256, 256))
    optimizer = getattr(torchao_optim, name)([p], lr = 0.01)
    host = module._StateOffloader(optimizer, pin_memory = False)
    out, kinds = [], []
    for _ in range(steps):
        p.grad = torch.randn_like(p)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            optimizer.step()
        if offload:
            # The real copy and rebind path, with host tensors standing in for the device state.
            host.finish(host.offload(device_of = lambda *args: torch.device("cpu")))
        kinds.append({k: type(optimizer.state[p][k]).__name__ for k in ("exp_avg", "exp_avg_sq")})
        out.append(p.detach().clone())
    return out, kinds, optimizer, host


@pytest.mark.parametrize("name", _CLASSES)
def test_offload_keeps_torchao_state_packed(name):
    reference, ref_kinds, _, _ = _trajectory(name, offload = False)
    got, kinds, optimizer, host = _trajectory(name, offload = True)
    # A dense copy_ used to dequantize the state: plain fp32 Adam from the second step on.
    assert kinds == ref_kinds
    assert all(k["exp_avg"].startswith("OptimState") for k in kinds)
    for a, b in zip(reference, got):
        assert torch.equal(a, b)
    state = next(iter(optimizer.state.values()))
    packed = sum(_packed_bytes(state[k]) for k in ("exp_avg", "exp_avg_sq"))
    # The two packed moments plus the scalar step: 3.9x (8-bit) / 7.5x (4-bit) under dense fp32.
    assert host.offloaded_bytes == packed + state["step"].nbytes
    assert packed * 3 < 2 * 256 * 256 * 4
    assert state["exp_avg"] is host.buffers[(next(iter(optimizer.state)), "exp_avg")]


def test_torchao_adam_steps_chunked_and_is_sized_packed():
    module = _module()
    p = torch.nn.Parameter(torch.randn(256, 256))
    optimizer = torchao_optim.AdamW8bit([p], lr = 0.01)
    assert module._chunk_safe(optimizer)
    p.grad = torch.randn_like(p)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        optimizer.step()
    exp_avg = optimizer.state[p]["exp_avg"]
    assert module._local_nbytes(exp_avg) == _packed_bytes(exp_avg)
    assert module._local_nbytes(exp_avg) < exp_avg.numel() * exp_avg.element_size() // 3


def _load(name, *parts):
    spec = importlib.util.spec_from_file_location(name, os.path.join(_ROOT, "unsloth", *parts))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_chunked_offload_keeps_the_row_chunked_4bit_step(monkeypatch):
    # torchao_chunked_step.py hooks a row-chunked 4-bit step on the instance; chunked offload steps must use it.
    monkeypatch.setenv("UNSLOTH_TORCHAO_CHUNK_ELEMENTS", str(128 * 256))
    rows = _load("_unsloth_torchao_chunked_step", "optimizers", "torchao_chunked_step.py")
    module = _module()
    results = []
    for offload in (False, True):
        torch.manual_seed(3)
        params = [torch.nn.Parameter(torch.randn(512, 256)) for _ in range(2)]
        optimizer = torchao_optim.AdamW4bit(params, lr = 0.01)
        assert rows.chunk_torchao_low_bit_step(optimizer)
        if offload:
            host = module._StateOffloader(optimizer, pin_memory = False, chunk_bytes = 1)
            optimizer.register_step_pre_hook(host._pre_step)
            optimizer.register_step_post_hook(host._post_step)
        calls = rows.STATS["chunk_calls"]
        for _ in range(2):
            for p in params:
                p.grad = torch.randn_like(p)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                optimizer.step()
        # Two weights of 4 row chunks each, two steps.
        assert rows.STATS["chunk_calls"] - calls == 16
        results.append([p.detach().clone() for p in params])
    for a, b in zip(*results):
        assert torch.equal(a, b)


@pytest.mark.skipif(not has_real_cuda(), reason = "needs CUDA")
@pytest.mark.parametrize("name", _CLASSES)
@pytest.mark.parametrize("chunk_bytes", [None, 1])
def test_cuda_offload_matches_on_device_torchao_steps_and_resumes(name, chunk_bytes):
    module = _module()

    def train(offload, steps = 4):
        torch.manual_seed(0)
        model = torch.nn.Sequential(
            torch.nn.Linear(256, 1024), torch.nn.GELU(), torch.nn.Linear(1024, 256)
        ).cuda()
        optimizer = getattr(torchao_optim, name)(model.parameters(), lr = 1e-3)
        if offload:
            assert module.offload_optimizer_state(optimizer, chunk_bytes = chunk_bytes) is not None
        x = torch.randn(32, 256, device = "cuda")
        for step in range(steps):
            (model(x + step) ** 2).mean().backward()
            optimizer.step()
            optimizer.zero_grad(set_to_none = True)
        return model, optimizer

    base_model, base_opt = train(False)
    head_model, head_opt = train(True)
    for a, b in zip(base_model.parameters(), head_model.parameters()):
        assert torch.equal(a, b)
    weight = base_model[0].weight
    head_weight = head_model[0].weight
    assert type(head_opt.state[head_weight]["exp_avg"]) is type(base_opt.state[weight]["exp_avg"])
    assert head_opt.state[head_weight]["exp_avg"].device.type == "cpu"
    offloader = head_opt._unsloth_state_offloader
    packed = sum(
        module._nbytes(v) for s in base_opt.state.values() for k, v in s.items() if k != "step"
    )
    assert offloader.offloaded_bytes == packed

    buffer = io.BytesIO()
    torch.save(head_opt.state_dict(), buffer)
    buffer.seek(0)
    saved = torch.load(buffer, map_location = "cpu", weights_only = False)
    resumed_model, resumed_opt = train(True, steps = 0)
    resumed_model.load_state_dict(head_model.state_dict())
    resumed_opt.load_state_dict(saved)
    resumed_weight = resumed_model[0].weight
    assert type(resumed_opt.state[resumed_weight]["exp_avg"]) is type(
        base_opt.state[weight]["exp_avg"]
    )
    assert resumed_opt.state[resumed_weight]["exp_avg"].device.type == "cpu"
    x = torch.randn(32, 256, device = "cuda")
    for model, optimizer in ((base_model, base_opt), (resumed_model, resumed_opt)):
        (model(x) ** 2).mean().backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none = True)
    for a, b in zip(base_model.parameters(), resumed_model.parameters()):
        assert torch.equal(a, b)
