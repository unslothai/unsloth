# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import importlib
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

torch = pytest.importorskip("torch")
pytest.importorskip("triton")

DIMS = dict(num_experts = 128, hidden_dim = 2048, intermediate_dim = 768, top_k = 8)
H100 = types.SimpleNamespace(
    name = "NVIDIA H100 80GB HBM3",
    major = 9,
    minor = 0,
    multi_processor_count = 132,
    shared_memory_per_block_optin = 232448,
)


@pytest.fixture
def ac(monkeypatch, tmp_path):
    # Skip unsloth/__init__.py (needs a GPU).
    for name, path in (
        ("unsloth", ROOT / "unsloth"),
        ("unsloth.kernels", ROOT / "unsloth" / "kernels"),
        ("unsloth.kernels.moe", ROOT / "unsloth" / "kernels" / "moe"),
    ):
        pkg = types.ModuleType(name)
        pkg.__path__ = [str(path)]
        monkeypatch.setitem(sys.modules, name, pkg)
    for name in list(sys.modules):
        if name.startswith("unsloth.kernels.moe."):
            monkeypatch.delitem(sys.modules, name)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.delenv("UNSLOTH_MOE_DISABLE_AUTOTUNE", raising = False)
    monkeypatch.delenv("UNSLOTH_MOE_AUTOTUNE_DRIVER_KEY", raising = False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: (9, 0))
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda *a, **k: H100)
    module = importlib.import_module("unsloth.kernels.moe.autotune_cache")
    monkeypatch.setattr(module, "_device_smem_per_block", lambda *a, **k: 1 << 20)
    module.clear_cache()
    yield module
    module.clear_cache()
    for name in list(sys.modules):
        if name.startswith("unsloth.kernels.moe."):
            sys.modules.pop(name, None)


def _tuned():
    from unsloth.kernels.moe.grouped_gemm.kernels.tuning import (
        KernelConfigBackward_dW,
        KernelConfigBackward_dX,
        KernelConfigForward,
    )
    return (
        KernelConfigForward(
            BLOCK_SIZE_M = 64, BLOCK_SIZE_N = 256, BLOCK_SIZE_K = 128, num_warps = 4, num_stages = 3
        ),
        KernelConfigBackward_dX(
            BLOCK_SIZE_M = 32, BLOCK_SIZE_N = 128, BLOCK_SIZE_K = 64, num_warps = 4, num_stages = 4
        ),
        KernelConfigBackward_dW(
            BLOCK_SIZE_M = 128, BLOCK_SIZE_N = 64, BLOCK_SIZE_K = 32, num_warps = 8, num_stages = 5
        ),
    )


def _new_process(ac, monkeypatch, driver):
    ac.clear_cache()
    monkeypatch.setattr(ac, "_DRIVER_VERSION", [driver], raising = False)
    calls = []

    def tune(*args, **kwargs):
        calls.append(1)
        return _tuned()

    monkeypatch.setattr(ac, "_run_moe_autotuning", tune)
    return calls


def test_driver_change_misses_the_disk_cache(ac, monkeypatch):
    calls = _new_process(ac, monkeypatch, "590.48.01")
    ac.get_or_autotune_moe_kernels(dtype = torch.bfloat16, **DIMS)
    assert calls == [1]

    calls = _new_process(ac, monkeypatch, "590.48.01")
    ac.get_or_autotune_moe_kernels(dtype = torch.bfloat16, **DIMS)
    assert calls == []

    calls = _new_process(ac, monkeypatch, "595.12")
    ac.get_or_autotune_moe_kernels(dtype = torch.bfloat16, **DIMS)
    assert calls == [1]


def test_driver_is_part_of_the_key_only_when_known(ac, monkeypatch):
    legacy = ac._get_cache_key(
        dtype = torch.bfloat16,
        device_capability = (9, 0),
        device_model = ("NVIDIA H100 80GB HBM3", 9, 0, 132),
        **DIMS,
    )
    keys = {}
    for driver in ("590.48.01", "595.12", None):
        ac.clear_cache()
        monkeypatch.setattr(ac, "_DRIVER_VERSION", [driver], raising = False)
        keys[driver] = ac._get_cache_key(
            dtype = torch.bfloat16, device_capability = (9, 0), device_model = ac._device_model(), **DIMS
        )
    assert keys["590.48.01"] != keys["595.12"]
    assert keys[None] == legacy and keys["590.48.01"] != legacy


def test_kill_switch_keeps_the_driver_out(ac, monkeypatch):
    monkeypatch.setenv("UNSLOTH_MOE_AUTOTUNE_DRIVER_KEY", "0")
    ac.clear_cache()
    assert ac._driver_version() is None
    assert ac._device_model() == ("NVIDIA H100 80GB HBM3", 9, 0, 132)


def test_nvrm_version_line_parses(ac):
    line_open = "NVRM version: NVIDIA UNIX Open Kernel Module for x86_64  590.48.01  Release Build  (dvs@x)  Mon Dec 8\n"
    line_old = (
        "NVRM version: NVIDIA UNIX x86_64 Kernel Module  535.104.05  Sat Aug 19 01:15:15 UTC 2023\n"
    )
    assert ac._parse_nvrm_version(line_open) == "590.48.01"
    assert ac._parse_nvrm_version(line_old) == "535.104.05"
    assert ac._parse_nvrm_version("garbage") is None


class _Nvml:
    def __init__(self, version):
        self.version = version

    def nvmlInit_v2(self):
        return 0

    def nvmlSystemGetDriverVersion(self, buf, length):
        buf.value = self.version.encode()
        return 0

    def nvmlShutdown(self):
        return 0


class _Cuda:
    def cuDriverGetVersion(self, out):
        out._obj.value = 12090
        return 0


def _hide_files(monkeypatch, files):
    import builtins

    real_open = builtins.open

    def fake_open(path, *args, **kwargs):
        path = str(path)
        if path.startswith(("/proc/driver/nvidia", "/sys/module/amdgpu")):
            if path in files:
                import io
                return io.StringIO(files[path])
            raise FileNotFoundError(path)
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", fake_open)


def _key(ac):
    return ac._get_cache_key(
        dtype = torch.bfloat16, device_capability = (9, 0), device_model = ac._device_model(), **DIMS
    )


def test_driver_patch_releases_without_procfs_get_distinct_keys(ac, monkeypatch):
    # Windows / procfs-less hosts: two driver builds share one CUDA API level (12090).
    import ctypes

    _hide_files(monkeypatch, {})
    monkeypatch.setattr(ac, "is_rocm_torch", lambda *a: False)
    keys = []
    for build in ("576.02", "576.57"):

        def cdll(name, build = build):
            if "nvidia-ml" in name or "nvml" in name:
                return _Nvml(build)
            if "cuda" in name:
                return _Cuda()
            raise OSError(name)

        monkeypatch.setattr(ctypes, "CDLL", cdll)
        ac.clear_cache()
        keys.append(_key(ac))
    assert keys[0] != keys[1], "driver patch releases collide on the CUDA API level"


def test_rocm_driver_versions_get_distinct_keys(ac, monkeypatch):
    import ctypes

    def no_lib(name):
        raise OSError(name)

    monkeypatch.setattr(ctypes, "CDLL", no_lib)
    monkeypatch.setattr(ac, "is_rocm_torch", lambda *a: True)
    keys = []
    for build in ("6.12.12", "6.14.14"):
        _hide_files(monkeypatch, {"/sys/module/amdgpu/version": build + "\n"})
        ac.clear_cache()
        keys.append(_key(ac))
    assert keys[0] != keys[1], "amdgpu driver builds collide"
