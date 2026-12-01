# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""The persisted MoE autotune config is keyed on the GPU driver: a driver update can change which tile wins,
so the entry tuned under the old driver is a miss (one retune), while the same driver keeps hitting. A host
whose driver is unreadable keeps the earlier key."""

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
    # Import autotune_cache without running unsloth/__init__.py (needs a GPU).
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
    """Fresh in-memory caches, as after a restart, on a host whose driver reads as ``driver``."""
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
    assert calls == [1]  # cold: tuned and saved

    calls = _new_process(ac, monkeypatch, "590.48.01")
    ac.get_or_autotune_moe_kernels(dtype = torch.bfloat16, **DIMS)
    assert calls == []  # same driver: disk hit

    calls = _new_process(ac, monkeypatch, "595.12")
    ac.get_or_autotune_moe_kernels(dtype = torch.bfloat16, **DIMS)
    assert calls == [1]  # driver update: the old entry is not reused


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
