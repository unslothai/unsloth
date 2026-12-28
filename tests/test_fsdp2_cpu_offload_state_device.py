# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import copy
import importlib.util
import os
import sys
import types

import pytest
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
dist = pytest.importorskip("torch.distributed")
if not dist.is_available():
    pytest.skip("torch.distributed unavailable", allow_module_level = True)


def _load(name, rel):
    # The modules alone: the unsloth package import needs a GPU and unsloth_zoo.
    for pkg, sub in (("unsloth", "unsloth"), ("unsloth.models", "unsloth/models"),
                     ("unsloth.optimizers", "unsloth/optimizers")):  # fmt: skip
        if pkg not in sys.modules:
            module = types.ModuleType(pkg)
            module.__path__ = [os.path.join(REPO, sub)]
            sys.modules[pkg] = module
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, os.path.join(REPO, rel))
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


@pytest.fixture(scope = "module")
def mesh(tmp_path_factory):
    from torch.distributed.device_mesh import DeviceMesh

    owned = not dist.is_initialized()
    if owned:
        store = tmp_path_factory.mktemp("rdzv") / "store"
        dist.init_process_group("gloo", init_method = f"file://{store}", rank = 0, world_size = 1)
    try:
        yield DeviceMesh("cuda", [0], _init_backend = False)
    finally:
        if owned:
            dist.destroy_process_group()


def _host_param(mesh, rows, cols, dtype, seed):
    from torch.distributed.tensor import DTensor, Shard
    from torch.distributed.tensor._dtensor_spec import DTensorSpec, TensorMeta

    g = torch.Generator().manual_seed(seed)
    local = torch.randn(rows, cols, generator = g).to(dtype)
    spec = DTensorSpec(
        mesh, (Shard(0),), tensor_meta = TensorMeta(local.shape, local.stride(), local.dtype)
    )
    p = torch.nn.Parameter(DTensor(local, spec, requires_grad = True))
    grad = torch.randn(rows, cols, generator = g).to(dtype)
    p.grad = DTensor(grad, spec, requires_grad = False)
    return p


def _host_locals(state):
    out = []
    for value in state.values():
        local = getattr(value, "_local_tensor", value)
        if torch.is_tensor(local) and local.numel() > 1:
            out.append(local.device.type)
    return out


def test_adamw_bf16_resume_keeps_host_moments(mesh):
    bf16 = _load("unsloth.optimizers.bf16_adamw", "unsloth/optimizers/bf16_adamw.py")
    p = _host_param(mesh, 64, 32, torch.bfloat16, 0)
    opt = bf16.AdamWBF16([p], lr = 1e-2, weight_decay = 0.0)
    opt.step()
    saved = copy.deepcopy(opt.state_dict())  # a checkpoint: no tensors shared with opt

    q = _host_param(mesh, 64, 32, torch.bfloat16, 0)
    with torch.no_grad():
        q._local_tensor.copy_(p._local_tensor)
    opt2 = bf16.AdamWBF16([q], lr = 1e-2, weight_decay = 0.0)
    opt2.load_state_dict(saved)
    devices = _host_locals(opt2.state[q])
    assert devices and set(devices) == {"cpu"}, devices
    for key in ("exp_avg", "exp_avg_sq"):
        moment = opt2.state[q][key]
        assert tuple(moment.shape) == tuple(q.shape)
        assert torch.equal(moment._local_tensor, opt.state[p][key]._local_tensor)

    opt.step()
    opt2.step()
    assert torch.equal(p._local_tensor, q._local_tensor)


def test_adamw_4bit_state_dict_keeps_host_shards(mesh):
    a4 = _load("unsloth.optimizers.adamw_4bit", "unsloth/optimizers/adamw_4bit.py")
    p = _host_param(mesh, 64, 256, torch.float32, 1)
    opt = a4.AdamW4bit([p], lr = 1e-3)
    opt.step()
    for packed in (False, True):
        opt._unsloth_dcp_export = packed
        try:
            exported = opt.state_dict()["state"][0]
        finally:
            opt._unsloth_dcp_export = False
        devices = _host_locals(exported)
        assert devices and set(devices) == {"cpu"}, (packed, exported.keys(), devices)
        key = "m_codes" if packed else "exp_avg"
        assert exported[key].shape[0] == p.shape[0], (packed, exported[key].shape)


@pytest.mark.parametrize("name", ["AdamW8bit", "AdamW4bit"])
def test_torchao_low_bit_adamw_steps_host_shards(mesh, name):
    ao = pytest.importorskip("torchao.optim")
    prepare = _load(
        "unsloth.models.fsdp2_torchao_optim", "unsloth/models/fsdp2_torchao_optim.py"
    ).prepare_torchao_dtensor_optimizer
    p, small = (_host_param(mesh, rows, 256, torch.bfloat16, 2) for rows in (32, 1))
    plain = [torch.nn.Parameter(q._local_tensor.clone()) for q in (p, small)]
    opt, ref = (getattr(ao, name)(params, lr = 1e-2) for params in ([p, small], plain))
    calls = []
    opt.register_step_pre_hook(lambda *a: calls.append("pre"))
    assert prepare(opt) and prepare(opt)
    for _ in range(2):
        for q, r in zip((p, small), plain):
            r.grad = q.grad._local_tensor.clone()
        opt.step()
        ref.step()
    assert calls == ["pre", "pre"]
    for q, r in zip((p, small), plain):
        assert q.grad is not None and torch.equal(q._local_tensor, r)
        for key in ("exp_avg", "exp_avg_sq"):
            local = opt.state[q][key]._local_tensor
            assert local.device.type == "cpu" and type(local) is type(ref.state[r][key]), key


def test_torchao_host_shards_step_with_a_learning_rate_from_the_card(mesh, monkeypatch):
    # accelerate's prepare moves the learning rate tensor to the GPU.
    ao = pytest.importorskip("torchao.optim")
    prepare = _load(
        "unsloth.models.fsdp2_torchao_optim", "unsloth/models/fsdp2_torchao_optim.py"
    ).prepare_torchao_dtensor_optimizer

    class _OnCard(torch.Tensor):
        def cpu(self):
            return self.as_subclass(torch.Tensor)

    seen = []
    monkeypatch.setattr(
        sys.modules[ao.AdamW8bit.__module__], "single_param_adam", lambda *a: seen.append(a)
    )
    monkeypatch.setattr(torch, "compile", lambda fn, **kwargs: fn)
    p = _host_param(mesh, 32, 256, torch.bfloat16, 3)
    opt = ao.AdamW8bit([p], lr = 1e-2)
    assert prepare(opt)
    opt.param_groups[0]["lr"] = torch.tensor(1e-2).as_subclass(_OnCard)
    opt.step()
    scalars = [t for t in seen[0] if torch.is_tensor(t) and t.ndim == 0]
    assert len(scalars) == 2 and all(type(t) is torch.Tensor for t in scalars)


def test_torchao_host_shards_keep_the_8bit_floor(mesh):
    # A weight whose gradient stops must not jump by m / eps: torchao_8bit_floor reaches this step too.
    ao = pytest.importorskip("torchao.optim")
    prepare = _load(
        "unsloth.models.fsdp2_torchao_optim", "unsloth/models/fsdp2_torchao_optim.py"
    ).prepare_torchao_dtensor_optimizer
    floor = _load(
        "unsloth.optimizers.torchao_8bit_floor", "unsloth/optimizers/torchao_8bit_floor.py"
    ).floor_torchao_8bit_state
    p = _host_param(mesh, 32, 256, torch.float32, 4)
    opt = ao.AdamW8bit([p], lr = 1e-3, weight_decay = 0.0)
    assert prepare(opt) and floor(opt)
    p.grad._local_tensor.mul_(1e-2)
    largest = 0.0
    for _ in range(5):
        before = p._local_tensor.detach().clone()
        opt.step()
        largest = max(largest, (p._local_tensor.detach() - before).abs().max().item())
        p.grad._local_tensor.zero_()
    assert 0 < largest < 1.1e-3, largest
