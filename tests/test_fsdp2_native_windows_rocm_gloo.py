# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import os
import sys

import pytest
import torch
import torch.distributed as dist
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_fsdp2_native_units import _load_native  # noqa: E402


class _GroupCreated(Exception):
    pass


class _Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([nn.Linear(4, 4) for _ in range(2)])

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


@pytest.fixture
def native(monkeypatch):
    for key in (
        "ACCELERATE_USE_CPU",
        "UNSLOTH_FSDP2_BACKEND",
        "UNSLOTH_FSDP2_DEVICE",
        "UNSLOTH_FSDP2_ALLOW_WINDOWS_ROCM_GLOO",
    ):
        monkeypatch.delenv(key, raising = False)
    for key, value in dict(UNSLOTH_FSDP2 = "1", WORLD_SIZE = "2", RANK = "0", LOCAL_RANK = "0").items():
        monkeypatch.setenv(key, value)
    module = _load_native()
    if dist.is_available() and dist.is_initialized():
        pytest.skip("a process group already exists in this process")
    return module


def _host(monkeypatch, native, platform, hip, nccl):
    """Fake a one-GPU host of this torch build; the stubbed group creation raises before any tensor moves."""
    monkeypatch.setattr(sys, "platform", platform)
    monkeypatch.setattr(torch.version, "hip", hip, raising = False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(dist, "is_nccl_available", lambda: nccl)

    def _ensure(
        device,
        backend = None,
        timeout = None,
    ):
        raise _GroupCreated((str(device), backend))

    monkeypatch.setattr(native, "_ensure_process_group", _ensure)


def _shard(native, **config):
    return native.shard_model(_Tiny(), native.FSDP2Config(**config))


def test_windows_rocm_gloo_on_gpu_is_refused(native, monkeypatch):
    _host(monkeypatch, native, "win32", "7.14.60850", nccl = False)
    with pytest.raises(RuntimeError, match = r"Windows with ROCm torch.*gloo.*ACCELERATE_USE_CPU=1"):
        _shard(native)


def test_windows_rocm_explicit_gloo_backend_is_refused(native, monkeypatch):
    _host(monkeypatch, native, "win32", "7.14.60850", nccl = False)
    with pytest.raises(RuntimeError, match = r"0xC0000005"):
        _shard(native, backend = "gloo")
    with pytest.raises(RuntimeError, match = r"0xC0000005"):
        _shard(native, backend = "cpu:gloo,cuda:gloo")


@pytest.mark.parametrize(
    "platform, hip, nccl, config, env",
    [
        ("linux", "7.2.0", False, {}, {}),
        ("win32", None, False, {}, {}),
        ("win32", "7.14.60850", True, {}, {}),
        ("win32", "7.14.60850", False, {"backend": "cpu:gloo,cuda:nccl"}, {}),
        ("win32", "7.14.60850", False, {"device": "cpu"}, {}),
        ("win32", "7.14.60850", False, {}, {"ACCELERATE_USE_CPU": "1"}),
        ("win32", "7.14.60850", False, {}, {"UNSLOTH_FSDP2_ALLOW_WINDOWS_ROCM_GLOO": "1"}),
    ],
)
def test_other_hosts_reach_the_process_group(native, monkeypatch, platform, hip, nccl, config, env):
    _host(monkeypatch, native, platform, hip, nccl)
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    with pytest.raises(_GroupCreated):
        _shard(native, **config)


def test_backend_strings():
    native = _load_native()
    assert native._gloo_carries_cuda("gloo")
    assert native._gloo_carries_cuda("GLOO")
    assert native._gloo_carries_cuda("cpu:gloo,cuda:gloo")
    assert not native._gloo_carries_cuda("nccl")
    assert not native._gloo_carries_cuda("cpu:gloo,cuda:nccl")
    assert not native._gloo_carries_cuda("cpu:gloo")
    assert not native._gloo_carries_cuda(None)


@pytest.mark.parametrize(
    "platform, hip, refused", [("win32", "7.14.60850", True), ("linux", "7.2.0", False)]
)
def test_sharded_load_mesh(native, monkeypatch, platform, hip, refused):
    import importlib.util

    path = os.path.join(os.path.dirname(native.__file__), "fsdp2_load.py")
    spec = importlib.util.spec_from_file_location("unsloth.models.fsdp2_load", path)
    load = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, load)
    spec.loader.exec_module(load)
    _host(monkeypatch, native, platform, hip, nccl = False)
    with pytest.raises(
        RuntimeError if refused else _GroupCreated, match = "0xC0000005" if refused else None
    ):
        load._default_load_mesh()
