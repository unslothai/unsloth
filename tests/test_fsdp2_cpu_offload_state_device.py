# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""FSDP2 CPUOffloadPolicy keeps parameter shards on the host under a GPU mesh. Optimizer state
exported by state_dict() or restored by load_state_dict() must stay on the host too:
DTensor.from_local would move every shard to the mesh device (a whole optimizer state of VRAM, or
a host / device mismatch in the CPU step). Runs on CPU: a "cuda" mesh over a gloo group is enough
to build such DTensors, and without a GPU a move to the mesh device raises."""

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

    # The next CPU step continues exactly.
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
