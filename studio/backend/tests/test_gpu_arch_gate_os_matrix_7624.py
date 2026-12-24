# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""OS x GPU-vendor matrix for the arch gate; inert cells assert the marker reader is never called."""

from __future__ import annotations

import json
import os
import struct
import subprocess
import sys
import types
from pathlib import Path

import pytest

# Imported eagerly so a fake torch is never in place when the real module graph loads.
from core.inference import llama_cpp
from core.inference.llama_cpp import (
    _IGPU_HOST_RESERVE_MIB,
    GgufLoadIntent,
    LlamaCppBackend,
)
from core.inference.tensor_fallback import TensorSplitRefused
from utils.hardware import hardware as hw, nvidia

MiB = 1024 * 1024
GIB = 1024**3
_TOTAL_BYTES = 32 * GIB

# gfx103X omits the gfx1033/1035/1036 iGPUs: no kernels, yet they outrank the dGPU on free memory.
GFX103X = ["gfx1030", "gfx1031", "gfx1032", "gfx1034"]
GFX110X = ["gfx1100", "gfx1101", "gfx1102", "gfx1103"]
GFX120X = ["gfx1200", "gfx1201"]

_OS_CELLS = {
    "windows": ("win32", "Windows"),
    "linux": ("linux", "Linux"),
    "wsl": ("linux", "Linux"),
    "macos": ("darwin", "Darwin"),
}
OS_KEYS = list(_OS_CELLS)


def _device(
    arch = "",
    *,
    free_mib = 12000,
    total_bytes = _TOTAL_BYTES,
    name = "AMD Radeon RX 6800",
    is_integrated = 0,
    arch_attr = "gcnArchName",
    describe_error = None,
):
    """One fake enumerated device. ``describe_error`` makes
    ``get_device_properties`` raise for it (a card torch cannot describe)."""
    return {
        "arch": arch,
        "free_mib": free_mib,
        "total_bytes": total_bytes,
        "name": name,
        "is_integrated": is_integrated,
        "arch_attr": arch_attr,
        "describe_error": describe_error,
    }


class _Props:
    """Stand-in for hipDeviceProp_t / cudaDeviceProp that sets only the arch attribute asked for."""

    def __init__(self, spec):
        self.name = spec["name"]
        self.total_memory = spec["total_bytes"]
        self.is_integrated = spec["is_integrated"]
        if spec["arch"]:
            setattr(self, spec["arch_attr"], spec["arch"])


def _gfx103x_pair():
    """The two-card gfx1030 + gfx1036 rig most of this matrix probes."""
    return [_device("gfx1030", free_mib = 12049), _device("gfx1036", free_mib = 12176)]


def _fake_torch(
    devices,
    *,
    vendor = "amd",
    cuda_available = None,
    reserved_bytes = 0,
):
    """Fake torch module per vendor: amd, amd_sdk (no version.hip), nvidia, cpu, or mps."""
    devices = list(devices)
    torch = types.ModuleType("torch")
    if vendor == "amd":
        torch.version = types.SimpleNamespace(hip = "7.1.0", cuda = None)
        torch.__version__ = "2.9.0+rocm7.1"
    elif vendor == "amd_sdk":
        torch.version = types.SimpleNamespace()
        torch.__version__ = "2.6.0+rocm6.4"
    elif vendor == "nvidia":
        torch.version = types.SimpleNamespace(hip = None, cuda = "12.4")
        torch.__version__ = "2.6.0+cu124"
    else:
        torch.version = types.SimpleNamespace(hip = None, cuda = None)
        torch.__version__ = "2.6.0+cpu"
    if vendor == "mps":
        torch.backends = types.SimpleNamespace(mps = types.SimpleNamespace(is_available = lambda: True))

    available = bool(devices) if cuda_available is None else cuda_available

    def _get_device_properties(ordinal):
        spec = devices[ordinal]
        if spec["describe_error"] is not None:
            raise spec["describe_error"]
        return _Props(spec)

    torch.cuda = types.SimpleNamespace(
        is_available = lambda: available,
        device_count = lambda: len(devices),
        mem_get_info = lambda o: (devices[o]["free_mib"] * MiB, devices[o]["total_bytes"]),
        memory_reserved = lambda o = None: reserved_bytes,
        get_device_properties = _get_device_properties,
    )
    return torch


def _install_torch(monkeypatch, *args, **kwargs):
    """Put a fake ``torch`` built from ``args`` / ``kwargs`` in ``sys.modules``."""
    monkeypatch.setitem(sys.modules, "torch", _fake_torch(*args, **kwargs))


def _binary_with_marker(tmp_path, payload):
    """Lay out ``<root>/UNSLOTH_PREBUILT_INFO.json`` with the binary path below
    it, matching the managed install layout the marker walk-up covers."""
    (tmp_path / "UNSLOTH_PREBUILT_INFO.json").write_text(json.dumps(payload), encoding = "utf-8")
    return str(tmp_path / "build" / "bin" / "llama-server")


def _apply_os(
    monkeypatch,
    os_key,
    *,
    is_rocm = False,
):
    """Pins the host OS; IS_ROCM gates the Windows free-VRAM cap, so it is set per vendor."""
    platform_name, system_name = _OS_CELLS[os_key]
    monkeypatch.setattr(llama_cpp.sys, "platform", platform_name)
    monkeypatch.setattr(hw.sys, "platform", platform_name)
    monkeypatch.setattr(hw.platform, "system", lambda: system_name)
    monkeypatch.setattr(hw, "IS_ROCM", is_rocm)
    # shutil.which needs a real Windows once sys.platform says win32.
    monkeypatch.setattr(nvidia, "_nvidia_smi_executable", lambda: "nvidia-smi")
    if platform_name == "linux" and not hasattr(os, "uname"):
        uname = types.SimpleNamespace(machine = "x86_64", release = "6.8.0")
        monkeypatch.setattr(os, "uname", lambda: uname, raising = False)
    if os_key == "wsl":
        # Pinned so the cell is a real WSL host rather than a relabelled Linux one.
        monkeypatch.setattr(llama_cpp, "_wsl_system_rocm_lib_dirs", lambda: ["/opt/rocm/lib"])


@pytest.fixture(autouse = True)
def _price_managed_memory_as_before(monkeypatch):
    """Turn off the Linux decline: these cells test the priced gate, which Windows ROCm still uses."""
    monkeypatch.setattr(
        LlamaCppBackend, "_linux_declines_default_managed_memory", staticmethod(lambda: False)
    )


@pytest.fixture(autouse = True)
def _clear_marker_cache():
    """read_install_marker memoizes per binary path with no invalidation, so a
    stale entry from another test would answer for this one."""
    import utils.llama_cpp_freshness as freshness

    freshness._marker_cache.clear()
    yield
    freshness._marker_cache.clear()


@pytest.fixture
def marker_spy(monkeypatch):
    """Records every install-marker read. The inertness claim for non-ROCm
    hosts is "the gate never ran", which only this can show."""
    import utils.llama_cpp_freshness as freshness

    real = freshness.read_install_marker
    calls: list = []

    def _spy(binary_path):
        calls.append(binary_path)
        return real(binary_path)

    monkeypatch.setattr(freshness, "read_install_marker", _spy)
    return calls


@pytest.fixture
def arch_map_spy(monkeypatch):
    """Records every per-device arch enumeration (the gate's second input)."""
    real = LlamaCppBackend._rocm_arch_by_physical_id
    calls: list = []

    def _spy():
        calls.append(True)
        return real()

    monkeypatch.setattr(LlamaCppBackend, "_rocm_arch_by_physical_id", staticmethod(_spy))
    return calls


@pytest.fixture
def probe_env(tmp_path, monkeypatch):
    """Force ``_get_gpu_memory`` down the torch fallback, hermetically: no
    nvidia-smi, a binary under tmp_path so a marker can be planted beside it,
    and no inherited visibility mask."""

    def _no_nvidia_smi(*args, **kwargs):
        raise FileNotFoundError("nvidia-smi")

    monkeypatch.setattr(subprocess, "run", _no_nvidia_smi)
    fake_binary = str(tmp_path / "build" / "bin" / "llama-server")
    monkeypatch.setattr(
        LlamaCppBackend, "_find_llama_server_binary", staticmethod(lambda: fake_binary)
    )
    for var in ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"):
        monkeypatch.delenv(var, raising = False)
    return fake_binary


def _install_cell(monkeypatch, tmp_path, os_key, vendor):
    """Set up one matrix cell and return the expected ``_get_gpu_free_memory``
    result. Every cell plants a marker covering NOTHING its devices report, so a
    gate that runs where it should not shows up as a dropped device."""
    if vendor == "nvidia":
        _apply_os(monkeypatch, os_key, is_rocm = False)
        _binary_with_marker(tmp_path, {"mapped_targets": GFX110X})
        if os_key == "macos":
            torch = _fake_torch([], vendor = "nvidia", cuda_available = False)
            expected = []
        else:
            torch = _fake_torch(
                [
                    _device(name = "NVIDIA GeForce RTX 4090", free_mib = 22000),
                    _device(name = "NVIDIA GeForce RTX 3090", free_mib = 18000),
                ],
                vendor = "nvidia",
            )
            expected = [(0, 22000), (1, 18000)]
    elif vendor == "amd":
        if os_key == "macos":
            _apply_os(monkeypatch, os_key, is_rocm = False)
            _binary_with_marker(tmp_path, {"mapped_targets": GFX103X})
            torch = _fake_torch([], vendor = "mps", cuda_available = False)
            expected = []
        else:
            _apply_os(monkeypatch, os_key, is_rocm = True)
            _binary_with_marker(tmp_path, {"mapped_targets": GFX103X})
            torch = _fake_torch(
                [
                    _device("gfx1030", free_mib = 12049, name = "AMD Radeon RX 6800"),
                    _device(
                        "gfx1036",
                        free_mib = 12176,
                        name = "AMD Radeon Graphics",
                        is_integrated = 1,
                    ),
                ],
                vendor = "amd",
            )
            # Plenty of RAM so the iGPU's shared-pool cap never binds; only the host reserve changes it.
            monkeypatch.setattr(
                LlamaCppBackend, "_available_system_memory_mib", staticmethod(lambda: 60000)
            )
            expected = [(0, 12049)]
    else:
        _apply_os(monkeypatch, os_key, is_rocm = False)
        _binary_with_marker(tmp_path, {"mapped_targets": GFX103X})
        torch = _fake_torch([], vendor = "cpu", cuda_available = False)
        expected = []
    monkeypatch.setitem(sys.modules, "torch", torch)
    return expected


CELLS = [(os_key, vendor) for os_key in OS_KEYS for vendor in ("nvidia", "amd", "cpu")]


class TestOsVendorMatrix:
    """The 12 cells, against the llama-server (gated) probe."""

    @pytest.mark.parametrize("os_key,vendor", CELLS)
    def test_cell_outcome(
        self, os_key, vendor, tmp_path, monkeypatch, probe_env, marker_spy, arch_map_spy
    ):
        expected = _install_cell(monkeypatch, tmp_path, os_key, vendor)
        assert LlamaCppBackend._get_gpu_free_memory(for_llama_server = True) == expected
        if vendor == "amd" and os_key != "macos":
            assert marker_spy, "the ROCm cell must consult the install marker"
            assert arch_map_spy, "the ROCm cell must enumerate device archs"
        else:
            assert marker_spy == [], f"{os_key}/{vendor} read the install marker"
            assert arch_map_spy == [], f"{os_key}/{vendor} enumerated device archs"

    @pytest.mark.parametrize("os_key,vendor", CELLS)
    def test_cell_is_unfiltered_by_default(
        self, os_key, vendor, tmp_path, monkeypatch, probe_env, marker_spy, arch_map_spy
    ):
        """The backwards-compatibility guarantee: every pre-existing caller
        (``for_llama_server`` off, the PyTorch RAG embedding picker included) keeps
        every device on every cell, the AMD one whose iGPU the gate drops too."""
        expected = _install_cell(monkeypatch, tmp_path, os_key, vendor)
        if vendor == "amd" and os_key != "macos":
            expected = [(0, 12049), (1, 12176 - _IGPU_HOST_RESERVE_MIB)]
        assert LlamaCppBackend._get_gpu_free_memory() == expected
        assert marker_spy == [], f"{os_key}/{vendor} read the install marker unasked"
        assert arch_map_spy == [], f"{os_key}/{vendor} enumerated device archs unasked"

    @pytest.mark.parametrize("os_key", OS_KEYS)
    def test_nvidia_smi_path_never_reaches_the_gate(
        self, os_key, tmp_path, monkeypatch, marker_spy, arch_map_spy
    ):
        """The common NVIDIA host answers from nvidia-smi and returns before the
        torch fallback the gate lives in. Separate from the cell above, which
        forces the fallback so "inert" is proven on both NVIDIA routes."""
        _apply_os(monkeypatch, os_key, is_rocm = False)
        binary = _binary_with_marker(tmp_path, {"mapped_targets": GFX110X})
        monkeypatch.setattr(
            LlamaCppBackend, "_find_llama_server_binary", staticmethod(lambda: binary)
        )
        for var in ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"):
            monkeypatch.delenv(var, raising = False)

        class _Result:
            returncode = 0
            stdout = "0, 22000, 24564\n1, 18000, 24564\n"

        monkeypatch.setattr(subprocess, "run", lambda *a, **k: _Result())
        monkeypatch.setitem(sys.modules, "torch", None)
        assert LlamaCppBackend._get_gpu_memory(for_llama_server = True) == [
            (0, 22000, 24564),
            (1, 18000, 24564),
        ]
        # The CUDA SM filter reads the marker too; the ROCm gate's own input stays unread.
        assert arch_map_spy == []

    @pytest.mark.parametrize("os_key", OS_KEYS)
    def test_cpu_only_host_without_torch_is_empty_and_quiet(
        self, os_key, tmp_path, monkeypatch, probe_env, marker_spy
    ):
        """No torch installed: the probe swallows the import error and returns an empty list."""
        _apply_os(monkeypatch, os_key, is_rocm = False)
        _binary_with_marker(tmp_path, {"mapped_targets": GFX103X})
        monkeypatch.setitem(sys.modules, "torch", None)
        assert LlamaCppBackend._get_gpu_memory(for_llama_server = True) == []
        assert marker_spy == []

    def test_macos_intel_radeon_shape_is_inert(self, tmp_path, monkeypatch, probe_env, marker_spy):
        """The second Apple shape: an Intel Mac with a Radeon, i.e. a CPU torch
        build that still reports an AMD device name. No ROCm exists there, so
        ``_torch_is_rocm`` is false and the marker stays unread."""
        _apply_os(monkeypatch, "macos", is_rocm = False)
        _binary_with_marker(tmp_path, {"mapped_targets": GFX103X})
        _install_torch(
            monkeypatch,
            [_device("", name = "AMD Radeon Pro 5500M", free_mib = 8000)],
            vendor = "cpu",
            cuda_available = False,
        )
        assert LlamaCppBackend._get_gpu_free_memory(for_llama_server = True) == []
        assert marker_spy == []


class TestAmdCoverageCases:
    """The substantive ROCm cells. Mock-based: no AMD hardware here."""

    @pytest.mark.parametrize("os_key", ["windows", "linux", "wsl"])
    def test_every_device_covered_drops_nothing(self, os_key, tmp_path, monkeypatch, probe_env):
        _apply_os(monkeypatch, os_key, is_rocm = True)
        _binary_with_marker(tmp_path, {"mapped_targets": GFX103X})
        _install_torch(
            monkeypatch,
            [_device("gfx1030", free_mib = 12049), _device("gfx1032", free_mib = 7000)],
            vendor = "amd",
        )
        assert LlamaCppBackend._get_gpu_free_memory(for_llama_server = True) == [
            (0, 12049),
            (1, 7000),
        ]

    @pytest.mark.parametrize("os_key", ["windows", "linux", "wsl"])
    def test_uncovered_igpu_is_dropped_and_dgpu_kept(
        self, os_key, tmp_path, monkeypatch, probe_env
    ):
        _apply_os(monkeypatch, os_key, is_rocm = True)
        _binary_with_marker(tmp_path, {"mapped_targets": GFX103X})
        _install_torch(
            monkeypatch,
            [
                _device("gfx1030", free_mib = 12049),
                _device("gfx1036", free_mib = 12176, is_integrated = 1),
            ],
            vendor = "amd",
        )
        monkeypatch.setattr(
            LlamaCppBackend, "_available_system_memory_mib", staticmethod(lambda: 60000)
        )
        assert LlamaCppBackend._get_gpu_free_memory(for_llama_server = True) == [(0, 12049)]

    @pytest.mark.parametrize("os_key", ["windows", "linux", "wsl"])
    def test_missing_marker_fails_open(self, os_key, tmp_path, monkeypatch, probe_env):
        _apply_os(monkeypatch, os_key, is_rocm = True)
        _install_torch(monkeypatch, _gfx103x_pair(), vendor = "amd")
        assert LlamaCppBackend._get_gpu_free_memory(for_llama_server = True) == [
            (0, 12049),
            (1, 12176),
        ]

    @pytest.mark.parametrize("os_key", ["windows", "linux", "wsl"])
    def test_empty_mapped_targets_fails_open(self, os_key, tmp_path, monkeypatch, probe_env):
        _apply_os(monkeypatch, os_key, is_rocm = True)
        _binary_with_marker(tmp_path, {"mapped_targets": []})
        _install_torch(monkeypatch, _gfx103x_pair(), vendor = "amd")
        assert LlamaCppBackend._get_gpu_free_memory(for_llama_server = True) == [
            (0, 12049),
            (1, 12176),
        ]

    @pytest.mark.parametrize("os_key", ["windows", "linux", "wsl"])
    def test_every_device_uncovered_empties_the_pool(
        self, os_key, tmp_path, monkeypatch, probe_env
    ):
        """A marker covering no present card leaves the probe empty; pinned as downstream test input."""
        _apply_os(monkeypatch, os_key, is_rocm = True)
        _binary_with_marker(tmp_path, {"mapped_targets": GFX120X})
        _install_torch(monkeypatch, _gfx103x_pair(), vendor = "amd")
        assert LlamaCppBackend._get_gpu_free_memory(for_llama_server = True) == []
        assert LlamaCppBackend._get_gpu_free_memory() == [(0, 12049), (1, 12176)]

    def test_amd_sdk_wheel_is_gated_on_every_os(self, tmp_path, monkeypatch, probe_env):
        """AMD SDK wheels leave version.hip unset, so a version.hip check would skip the gate for
        issue 7624."""
        _apply_os(monkeypatch, "windows", is_rocm = True)
        _binary_with_marker(tmp_path, {"mapped_targets": GFX103X})
        _install_torch(monkeypatch, _gfx103x_pair(), vendor = "amd_sdk")
        assert LlamaCppBackend._get_gpu_free_memory(for_llama_server = True) == [(0, 12049)]


class TestWslIsNotWindows:
    """ROCm under WSL reports linux, so the Windows-only free-VRAM cap (issue 8403) must not engage."""

    def _probe(self, monkeypatch, tmp_path, os_key):
        _apply_os(monkeypatch, os_key, is_rocm = True)
        _binary_with_marker(tmp_path, {"mapped_targets": GFX103X})
        monkeypatch.setitem(
            sys.modules,
            "torch",
            _fake_torch(
                [
                    _device("gfx1030", free_mib = 20000),
                    _device("gfx1036", free_mib = 12176),
                ],
                vendor = "amd",
                # On Windows the driver's free over-reports; capped to total - reserved = 8192 MiB.
                reserved_bytes = 24 * 1024**3,
            ),
        )
        return LlamaCppBackend._get_gpu_free_memory(for_llama_server = True)

    def test_windows_caps_free_against_the_allocator(self, tmp_path, monkeypatch, probe_env):
        assert self._probe(monkeypatch, tmp_path, "windows") == [(0, 8192)]

    def test_wsl_keeps_the_driver_reading(self, tmp_path, monkeypatch, probe_env):
        assert self._probe(monkeypatch, tmp_path, "wsl") == [(0, 20000)]

    def test_linux_keeps_the_driver_reading(self, tmp_path, monkeypatch, probe_env):
        assert self._probe(monkeypatch, tmp_path, "linux") == [(0, 20000)]


class TestVisibilityMaskMapping:
    """Gate keys on physical ids, torch on visible ordinals; mixing them drops the wrong card."""

    def test_hip_mask_reversing_the_order_drops_the_right_card(
        self, tmp_path, monkeypatch, probe_env
    ):
        # HIP_VISIBLE_DEVICES=1,0: an ordinal/physical mix-up returns (1, 12176) not (0, 5000).
        _apply_os(monkeypatch, "linux", is_rocm = True)
        _binary_with_marker(tmp_path, {"mapped_targets": GFX103X})
        monkeypatch.setenv("HIP_VISIBLE_DEVICES", "1,0")
        monkeypatch.setitem(
            sys.modules,
            "torch",
            _fake_torch(
                [
                    _device("gfx1036", free_mib = 12176),
                    _device("gfx1030", free_mib = 5000),
                ],
                vendor = "amd",
            ),
        )
        assert LlamaCppBackend._rocm_arch_by_physical_id() == {1: "gfx1036", 0: "gfx1030"}
        assert LlamaCppBackend._get_gpu_free_memory(for_llama_server = True) == [(0, 5000)]

    def test_rocr_mask_with_a_gap_maps_by_physical_id(self, tmp_path, monkeypatch, probe_env):
        _apply_os(monkeypatch, "linux", is_rocm = True)
        _binary_with_marker(tmp_path, {"mapped_targets": GFX110X})
        monkeypatch.setenv("ROCR_VISIBLE_DEVICES", "2,3")
        _install_torch(
            monkeypatch,
            [_device("gfx1100", free_mib = 9000), _device("gfx1036", free_mib = 12176)],
            vendor = "amd",
        )
        assert LlamaCppBackend._get_gpu_free_memory(for_llama_server = True) == [(2, 9000)]

    def test_windows_ignores_a_stray_rocr_mask(self, tmp_path, monkeypatch, probe_env):
        # Windows HIP has no ROCr layer, so ROCR_VISIBLE_DEVICES must not be read as the map.
        _apply_os(monkeypatch, "windows", is_rocm = True)
        _binary_with_marker(tmp_path, {"mapped_targets": GFX110X})
        monkeypatch.setenv("ROCR_VISIBLE_DEVICES", "2,3")
        _install_torch(
            monkeypatch,
            [_device("gfx1100", free_mib = 9000), _device("gfx1036", free_mib = 12176)],
            vendor = "amd",
        )
        assert LlamaCppBackend._get_gpu_free_memory(for_llama_server = True) == [(0, 9000)]

    def test_hip_mask_wins_over_cuda_mask(self, tmp_path, monkeypatch, probe_env):
        # HIP is the mask the ROCm runtime honors, so it decides the physical ids.
        _apply_os(monkeypatch, "linux", is_rocm = True)
        _binary_with_marker(tmp_path, {"mapped_targets": GFX103X})
        monkeypatch.setenv("HIP_VISIBLE_DEVICES", "3,1")
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
        _install_torch(
            monkeypatch,
            [_device("gfx1036", free_mib = 12176), _device("gfx1030", free_mib = 5000)],
            vendor = "amd",
        )
        assert LlamaCppBackend._get_gpu_free_memory(for_llama_server = True) == [(1, 5000)]

    def test_empty_mask_reports_no_gpu(self, tmp_path, monkeypatch, probe_env):
        _apply_os(monkeypatch, "linux", is_rocm = True)
        _binary_with_marker(tmp_path, {"mapped_targets": GFX103X})
        monkeypatch.setenv("HIP_VISIBLE_DEVICES", "")
        monkeypatch.setitem(sys.modules, "torch", _fake_torch([], vendor = "amd"))
        assert LlamaCppBackend._get_gpu_free_memory(for_llama_server = True) == []


class TestArchStringRobustness:
    """Both sides of the comparison are normalised: the manifest token and the
    driver's arch string. A device must never be dropped over spelling."""

    @pytest.mark.parametrize(
        "reported",
        [
            "gfx1030",
            "GFX1030",
            "  gfx1030  ",
            "gfx1030:xnack-",
            "gfx1030:sramecc+:xnack-",
            "GFX1030:SRAMECC+:XNACK-",
        ],
        ids = [
            "plain",
            "uppercase",
            "whitespace",
            "xnack",
            "sramecc_xnack",
            "uppercase_suffixed",
        ],
    )
    def test_covered_device_survives_every_spelling(
        self, reported, tmp_path, monkeypatch, probe_env
    ):
        _apply_os(monkeypatch, "linux", is_rocm = True)
        _binary_with_marker(tmp_path, {"mapped_targets": GFX103X})
        _install_torch(
            monkeypatch,
            [_device(reported, free_mib = 12049), _device("gfx1036", free_mib = 12176)],
            vendor = "amd",
        )
        assert LlamaCppBackend._get_gpu_free_memory(for_llama_server = True) == [(0, 12049)]

    @pytest.mark.parametrize(
        "token", ["GFX1030", " gfx1030 ", "gfx1030:xnack-", "gfx1030:sramecc+:xnack-"]
    )
    def test_marker_token_spellings_are_normalised_too(
        self, token, tmp_path, monkeypatch, probe_env
    ):
        _apply_os(monkeypatch, "linux", is_rocm = True)
        _binary_with_marker(tmp_path, {"mapped_targets": [token]})
        _install_torch(monkeypatch, _gfx103x_pair(), vendor = "amd")
        assert LlamaCppBackend._get_gpu_free_memory(for_llama_server = True) == [(0, 12049)]

    @pytest.mark.parametrize("attr", ["gcnArchName", "gcn_arch_name", "arch_name", "gfx_arch_name"])
    def test_every_arch_attribute_spelling_is_read(self, attr, tmp_path, monkeypatch, probe_env):
        # AMD SDK / Radeon wheels populate only one of these; reading one would fail the gate open.
        _apply_os(monkeypatch, "linux", is_rocm = True)
        _binary_with_marker(tmp_path, {"mapped_targets": GFX103X})
        _install_torch(
            monkeypatch,
            [
                _device("gfx1030", free_mib = 12049, arch_attr = attr),
                _device("gfx1036", free_mib = 12176, arch_attr = attr),
            ],
            vendor = "amd",
        )
        assert LlamaCppBackend._get_gpu_free_memory(for_llama_server = True) == [(0, 12049)]

    def test_blank_arch_fails_open(self, tmp_path, monkeypatch, probe_env):
        _apply_os(monkeypatch, "linux", is_rocm = True)
        _binary_with_marker(tmp_path, {"mapped_targets": GFX103X})
        _install_torch(
            monkeypatch,
            [_device("gfx1030", free_mib = 12049), _device("", free_mib = 12176)],
            vendor = "amd",
        )
        assert LlamaCppBackend._get_gpu_free_memory(for_llama_server = True) == [
            (0, 12049),
            (1, 12176),
        ]

    def test_undescribable_device_fails_open(self, tmp_path, monkeypatch, probe_env):
        _apply_os(monkeypatch, "linux", is_rocm = True)
        _binary_with_marker(tmp_path, {"mapped_targets": GFX103X})
        _install_torch(
            monkeypatch,
            [
                _device("gfx1030", free_mib = 12049),
                _device(
                    "gfx1036",
                    free_mib = 12176,
                    describe_error = RuntimeError("hipGetDeviceProperties failed"),
                ),
                _device("gfx1036", free_mib = 3000),
            ],
            vendor = "amd",
        )
        assert LlamaCppBackend._get_gpu_free_memory(for_llama_server = True) == [
            (0, 12049),
            (1, 12176),
        ]

    def test_marker_junk_tokens_are_ignored_not_matched(self, tmp_path, monkeypatch, probe_env):
        _apply_os(monkeypatch, "linux", is_rocm = True)
        _binary_with_marker(tmp_path, {"mapped_targets": ["", "   ", "gfx1030"]})
        assert LlamaCppBackend._installed_llama_gfx_archs(
            str(tmp_path / "build" / "bin" / "llama-server")
        ) == frozenset({"gfx1030"})


def _priced_layout(**fields):
    """A readable layout: untied embeddings, nothing CPU-pinned, no MTP blocks."""
    from core.inference.offload_layout import ModelLayout

    values = {"complete": True, "lm_head_bytes": 1}
    values.update(fields)
    return ModelLayout(**values)


def _run_auto_load(
    monkeypatch,
    tmp_path,
    torch,
    marker_targets,
    *,
    returncode = 1,
    output = "",
    env_extra = None,
    model_bytes = 1024,
    capture = None,
    intent_kwargs = None,
    apu_ram_stub = None,
    host_offload_stub = None,
    backend = None,
    mmproj_bytes = 0,
    server_caps = None,
):
    """Runs an automatic load and returns the spawned (cmd, env) list, so placement is what gets tested."""
    if marker_targets is not None:
        _binary_with_marker(tmp_path, {"mapped_targets": marker_targets})
    binary = str(tmp_path / "build" / "bin" / "llama-server")
    monkeypatch.setitem(sys.modules, "torch", torch)

    def _gguf_string(value):
        encoded = value.encode()
        return struct.pack("<Q", len(encoded)) + encoded

    metadata = _gguf_string("general.architecture") + struct.pack("<I", 8) + _gguf_string("llama")
    gguf = tmp_path / "model.gguf"
    gguf.write_bytes(struct.pack("<IIQQ", 0x46554747, 3, 0, 1) + metadata)

    # Replays a second load onto the prior state to catch inherited per-load state.
    backend = backend if backend is not None else LlamaCppBackend()
    if capture is not None:
        capture["backend"] = backend
    backend._read_gguf_metadata = lambda _path: None
    backend._can_estimate_kv = lambda: False
    # Unplaceable model_bytes makes _select_gpus return (None, True), so --fit on owns placement.
    backend._get_gguf_size_bytes = lambda _path: model_bytes
    if mmproj_bytes:
        mmproj = tmp_path / "mmproj.gguf"
        mmproj.write_bytes(b"GGUF")
        backend._mmproj_vram_bytes = lambda _path: mmproj_bytes
        backend._resolve_launch_mmproj_path = lambda **_kwargs: str(mmproj)
    else:
        backend._mmproj_vram_bytes = lambda _path: 0
        backend._resolve_launch_mmproj_path = lambda **_kwargs: None
    if "_tensor_spill_layout" not in vars(backend):
        backend._tensor_spill_layout = lambda _path, **_kw: _priced_layout()
    # APU RAM preflights off by default; tests about them pass their own stubs.
    backend._apu_ram_shortfall_message = apu_ram_stub or (lambda *_args, **_kwargs: None)
    backend._host_offload_shortfall_message = host_offload_stub or (lambda *_args, **_kwargs: None)
    backend._find_llama_server_binary = lambda include_denied = False: binary
    backend._fit_off_retry_eligible = lambda *_args, **_kwargs: False
    backend.probe_server_capabilities = lambda _binary: {"found": True, **(server_caps or {})}
    backend._record_server_pid = lambda _pid: None
    backend._clear_server_pid = lambda: None
    _base_env = {"PATH": os.environ.get("PATH", ""), **(env_extra or {})}
    backend._llama_server_env_for_binary = lambda _binary: dict(_base_env)
    monkeypatch.setattr(
        LlamaCppBackend, "_is_vulkan_backend", staticmethod(lambda _binary = None: False)
    )

    launches = []

    class _Process:
        pid = 123
        stdout = ()

        def __init__(self, code):
            self.returncode = code

        def poll(self):
            return returncode

        def terminate(self):
            return None

        def wait(self, timeout = None):
            return returncode

        def kill(self):
            return None

    def _popen(cmd, **kwargs):
        launches.append((list(cmd), dict(kwargs["env"])))
        return _Process(returncode)

    def _wait_for_health(timeout, **_kw):
        backend._stdout_lines = [output]
        return returncode is None

    backend._wait_for_health = _wait_for_health
    backend._prepare_cpu_fallback_launch = lambda *_a, **_kw: None
    monkeypatch.setattr(subprocess, "Popen", _popen)
    try:
        backend.load_model(
            GgufLoadIntent(
                gguf_path = str(gguf),
                model_identifier = "owner/model",
                **(intent_kwargs or {}),
            )
        )
    except Exception as exc:
        if capture is not None:
            capture["error"] = exc
    return launches


def _visibility(env):
    return {
        name: env.get(name)
        for name in ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES")
        if env.get(name) is not None
    }


class TestEveryDeviceUncoveredDownstream:
    """Mock-based. The issue 7624 shape keeps one covered card; a marker covering neither empties it."""

    def test_one_covered_device_is_pinned(self, tmp_path, monkeypatch, probe_env):
        """Auto placement pins only the covered dGPU; the iGPU's shared RAM would otherwise outrank it."""
        _apply_os(monkeypatch, "linux", is_rocm = True)
        torch = _fake_torch(
            [
                _device("gfx1030", free_mib = 12049),
                _device("gfx1036", free_mib = 30000, is_integrated = 1),
            ],
            vendor = "amd",
        )
        monkeypatch.setattr(
            LlamaCppBackend, "_available_system_memory_mib", staticmethod(lambda: 60000)
        )
        launches = _run_auto_load(monkeypatch, tmp_path, torch, GFX103X, returncode = None)
        assert len(launches) == 1
        _cmd, env = launches[0]
        # Masked at ROCr: a HIP-only mask still enumerates every agent and can segfault.
        assert _visibility(env) == {"ROCR_VISIBLE_DEVICES": "0", "CUDA_VISIBLE_DEVICES": "0"}

    def test_all_uncovered_degrades_to_cpu(self, tmp_path, monkeypatch, probe_env):
        """All-uncovered must mask the child to CPU; leaving cards visible makes llama-server die."""
        _apply_os(monkeypatch, "linux", is_rocm = True)
        torch = _fake_torch(_gfx103x_pair(), vendor = "amd")
        launches = _run_auto_load(
            monkeypatch,
            tmp_path,
            torch,
            GFX120X,
            returncode = 1,
            output = "ROCm error: device kernel image is invalid",
        )
        assert len(launches) == 1, "the arch-crash retry cannot fire without a pinned set"
        _cmd, env = launches[0]
        # the -1 sentinel has no portable ROCR form
        assert _visibility(env) == {"HIP_VISIBLE_DEVICES": "-1", "CUDA_VISIBLE_DEVICES": "-1"}

    def test_all_uncovered_keeps_an_inherited_rocr_mask(self, tmp_path, monkeypatch, probe_env):
        """Forced-CPU must not clear an inherited ROCR mask; ROCr hides segfaulting agents below HIP."""
        _apply_os(monkeypatch, "linux", is_rocm = True)
        torch = _fake_torch(_gfx103x_pair(), vendor = "amd")
        launches = _run_auto_load(
            monkeypatch,
            tmp_path,
            torch,
            GFX120X,
            returncode = None,
            env_extra = {"ROCR_VISIBLE_DEVICES": "1"},
        )
        assert len(launches) == 1
        _cmd, env = launches[0]
        assert _visibility(env) == {
            "HIP_VISIBLE_DEVICES": "-1",
            "ROCR_VISIBLE_DEVICES": "1",
            "CUDA_VISIBLE_DEVICES": "-1",
        }

    def test_the_forced_cpu_server_reports_zero_vram(self, tmp_path, monkeypatch, probe_env):
        """Masked-off server reports exactly False VRAM: training_vram checks is not False."""
        _apply_os(monkeypatch, "linux", is_rocm = True)
        torch = _fake_torch(_gfx103x_pair(), vendor = "amd")
        capture: dict = {}
        launches = _run_auto_load(
            monkeypatch, tmp_path, torch, GFX120X, returncode = None, capture = capture
        )
        _cmd, env = launches[0]
        assert _visibility(env) == {"HIP_VISIBLE_DEVICES": "-1", "CUDA_VISIBLE_DEVICES": "-1"}
        assert capture["backend"]._gpu_offload_active is False

    def test_a_covered_host_still_classifies_normally(self, tmp_path, monkeypatch, probe_env):
        """Only the gate forces zero VRAM; a covered host keeps the classifier's answer."""
        _apply_os(monkeypatch, "linux", is_rocm = True)
        torch = _fake_torch(
            [_device("gfx1030", free_mib = 12049), _device("gfx1031", free_mib = 12176)],
            vendor = "amd",
        )
        capture: dict = {}
        _run_auto_load(monkeypatch, tmp_path, torch, GFX103X, returncode = None, capture = capture)
        assert capture["backend"]._gpu_offload_active is not False

    def test_all_uncovered_names_the_devices_in_the_warning(self, tmp_path, monkeypatch, probe_env):
        """CPU fallback warning must list present devices and that the build covers none (issue 7624)."""
        _apply_os(monkeypatch, "linux", is_rocm = True)
        torch = _fake_torch(_gfx103x_pair(), vendor = "amd")
        # structlog, so caplog cannot see these records.
        warnings = []
        monkeypatch.setattr(
            llama_cpp.logger,
            "warning",
            lambda msg, *a, **kw: warnings.append(msg % a if a else msg),
        )
        _run_auto_load(monkeypatch, tmp_path, torch, GFX120X, returncode = 1)
        _hits = [w for w in warnings if "falls back to CPU" in w]
        assert len(_hits) == 1, warnings
        assert "0 (gfx1030)" in _hits[0] and "1 (gfx1036)" in _hits[0]

    def test_partial_coverage_never_reaches_the_cpu_fallback(
        self, tmp_path, monkeypatch, probe_env
    ):
        """A normal issue 7624 host still pins its survivor and skips the CPU fallback's ungated probe."""
        _apply_os(monkeypatch, "linux", is_rocm = True)
        torch = _fake_torch(_gfx103x_pair(), vendor = "amd")
        _ungated = []
        _real = LlamaCppBackend._get_gpu_memory

        def _spy(binary = None, *, for_llama_server = False):
            if not for_llama_server:
                _ungated.append(binary)
            return _real(binary, for_llama_server = for_llama_server)

        monkeypatch.setattr(LlamaCppBackend, "_get_gpu_memory", staticmethod(_spy))
        launches = _run_auto_load(monkeypatch, tmp_path, torch, GFX103X, returncode = None)
        assert len(launches) == 1
        _cmd, env = launches[0]
        assert _visibility(env) == {"ROCR_VISIBLE_DEVICES": "0", "CUDA_VISIBLE_DEVICES": "0"}
        assert _ungated == [], "a covered device was found; the ungated re-probe is dead weight"

    def test_a_model_too_large_to_pin_still_masks_the_uncovered_card(
        self, tmp_path, monkeypatch, probe_env
    ):
        """Too-large models still mask the uncovered card, or the child dies enumerating it."""
        _apply_os(monkeypatch, "linux", is_rocm = True)
        torch = _fake_torch(_gfx103x_pair(), vendor = "amd")
        launches = _run_auto_load(
            monkeypatch,
            tmp_path,
            torch,
            GFX103X,
            returncode = None,
            model_bytes = 400 * 1024**3,
        )
        assert len(launches) == 1
        cmd, env = launches[0]
        assert cmd[cmd.index("--fit") + 1] == "on"
        assert _visibility(env) == {"ROCR_VISIBLE_DEVICES": "0", "CUDA_VISIBLE_DEVICES": "0"}

    def test_full_coverage_leaves_a_fit_owned_launch_unmasked(
        self, tmp_path, monkeypatch, probe_env
    ):
        """Fully covered hosts write no mask on the unpinned --fit arm, so the pin is the gate's doing."""
        _apply_os(monkeypatch, "linux", is_rocm = True)
        torch = _fake_torch(
            [_device("gfx1030", free_mib = 12049), _device("gfx1031", free_mib = 12176)],
            vendor = "amd",
        )
        launches = _run_auto_load(
            monkeypatch,
            tmp_path,
            torch,
            GFX103X,
            returncode = None,
            model_bytes = 400 * 1024**3,
        )
        assert len(launches) == 1
        cmd, env = launches[0]
        assert cmd[cmd.index("--fit") + 1] == "on"
        assert _visibility(env) == {}

    def test_cuda_host_with_no_gpu_does_not_reprobe(self, tmp_path, monkeypatch, probe_env):
        """The ROCm guard precedes the ungated re-probe, since on CUDA or CPU hosts it would cost
        every load."""
        _apply_os(monkeypatch, "linux", is_rocm = False)
        torch = _fake_torch([], vendor = "nvidia")
        _probes = []
        _real = LlamaCppBackend._get_gpu_memory

        def _spy(binary = None, *, for_llama_server = False):
            _probes.append(for_llama_server)
            return _real(binary, for_llama_server = for_llama_server)

        monkeypatch.setattr(LlamaCppBackend, "_get_gpu_memory", staticmethod(_spy))
        launches = _run_auto_load(monkeypatch, tmp_path, torch, GFX110X, returncode = None)
        assert len(launches) == 1
        _cmd, env = launches[0]
        assert _visibility(env) == {}
        assert _probes == [True], "the ungated re-probe must not run off ROCm"


class TestArchCrashRetryEnv:
    """Arch-crash respawn after an APU pin, which dies with invalid kernel image, must retry on the dGPU."""

    def _apu_then_dgpu(self, monkeypatch):
        _apply_os(monkeypatch, "linux", is_rocm = True)
        monkeypatch.setattr(
            LlamaCppBackend, "_rocm_unified_memory_gpu_ids", staticmethod(lambda: {0})
        )
        monkeypatch.setattr(
            LlamaCppBackend, "_available_system_memory_mib", staticmethod(lambda: 60000)
        )
        return _fake_torch(
            [
                _device("gfx1151", free_mib = 40000, total_bytes = 8 * GIB, is_integrated = 1),
                _device("gfx1030", free_mib = 12049),
            ],
            vendor = "amd",
        )

    def test_retry_on_a_discrete_card_drops_unified_memory_env(
        self, tmp_path, monkeypatch, probe_env
    ):
        """GGML_CUDA_ENABLE_UNIFIED_MEMORY is decided for the CRASHED set. Left
        in place, the respawn on the dGPU keeps env that
        _amd_apu_wants_unified_memory's own docstring says hurts discrete GPUs."""
        torch = self._apu_then_dgpu(monkeypatch)
        launches = _run_auto_load(
            monkeypatch,
            tmp_path,
            torch,
            None,  # no marker: the proactive gate fails open, so the crash path runs
            returncode = 1,
            output = "ROCm error: device kernel image is invalid",
            model_bytes = 10 * GIB,
        )
        # The --fit off retry spawns each launch twice, so select by mask, not position.
        assert launches[0][1].get("GGML_CUDA_ENABLE_UNIFIED_MEMORY") == "1"
        _retry = [env for _c, env in launches if env.get("ROCR_VISIBLE_DEVICES") == "1"]
        assert _retry, "the arch-crash retry did not fire"
        assert all("GGML_CUDA_ENABLE_UNIFIED_MEMORY" not in env for env in _retry)

    def test_the_no_binary_for_gpu_spelling_also_fires_the_retry(
        self, tmp_path, monkeypatch, probe_env
    ):
        """The hipErrorNoBinaryForGpu wording must also fire the arch retry, not only InvalidImage."""
        torch = self._apu_then_dgpu(monkeypatch)
        launches = _run_auto_load(
            monkeypatch,
            tmp_path,
            torch,
            None,
            returncode = 1,
            output = "ROCm error: no kernel image is available for execution on the device",
        )
        _retry = [env for _c, env in launches if env.get("ROCR_VISIBLE_DEVICES") == "1"]
        assert _retry, "the retry did not fire on the NoBinaryForGpu wording"

    def test_a_user_set_unified_memory_value_survives_the_retry(
        self, tmp_path, monkeypatch, probe_env
    ):
        """setdefault keeps a pre-existing env value; on retry only what this launch set is withdrawn."""
        torch = self._apu_then_dgpu(monkeypatch)
        monkeypatch.setenv("GGML_CUDA_ENABLE_UNIFIED_MEMORY", "1")
        launches = _run_auto_load(
            monkeypatch,
            tmp_path,
            torch,
            None,
            returncode = 1,
            output = "ROCm error: device kernel image is invalid",
            env_extra = {"GGML_CUDA_ENABLE_UNIFIED_MEMORY": "1"},
        )
        _retry = [env for _c, env in launches if env.get("ROCR_VISIBLE_DEVICES") == "1"]
        assert _retry, "the arch-crash retry did not fire"
        assert all(env.get("GGML_CUDA_ENABLE_UNIFIED_MEMORY") == "1" for env in _retry)

    def _big_then_small_discrete(self, monkeypatch):
        """Both cards discrete, so neither pool reading is capped against system RAM and
        the survivor is genuinely too small to hold what the crashed card held."""
        _apply_os(monkeypatch, "linux", is_rocm = True)
        monkeypatch.setattr(LlamaCppBackend, "_rocm_unified_memory_gpu_ids", staticmethod(set))
        monkeypatch.setattr(
            LlamaCppBackend, "_available_system_memory_mib", staticmethod(lambda: 20_000)
        )
        return _fake_torch(
            [_device("gfx1030", free_mib = 40_000), _device("gfx900", free_mib = 4_000)],
            vendor = "amd",
        )

    def test_the_retry_reprices_the_spill_against_the_narrowed_pool(
        self, tmp_path, monkeypatch, probe_env
    ):
        """Retry must reprice the spill against the survivor pool, or the host guard misses an OOM."""
        torch = self._big_then_small_discrete(monkeypatch)
        capture = {}
        launches = _run_auto_load(
            monkeypatch,
            tmp_path,
            torch,
            None,
            returncode = 1,
            output = "ROCm error: device kernel image is invalid",
            model_bytes = 30 * 1024**3,
            host_offload_stub = LlamaCppBackend._host_offload_shortfall_message,
            capture = capture,
        )

        assert launches, "the first launch never ran, so the retry is not what was tested"
        assert "does not fit in GPU memory" in (
            capture["backend"].last_load_warning or ""
        ), "the retry did not reprice the spill against the narrowed pool"

    def _arch_retry_launches(self, tmp_path, monkeypatch, capture, **kwargs):
        """Returns (first_argv, retry_argv) for the narrowed-pool retry, told apart by the mask."""
        torch = self._big_then_small_discrete(monkeypatch)
        launches = _run_auto_load(
            monkeypatch,
            tmp_path,
            torch,
            None,
            returncode = 1,
            output = "ROCm error: device kernel image is invalid",
            host_offload_stub = LlamaCppBackend._host_offload_shortfall_message,
            capture = capture,
            **kwargs,
        )
        assert launches, "the first launch never ran, so the retry is not what was tested"
        _retry = [cmd for cmd, env in launches if env.get("ROCR_VISIBLE_DEVICES") == "1"]
        assert _retry, "the arch-crash retry did not fire"
        return launches[0][0], _retry[0]

    @pytest.mark.parametrize(
        "extra_args",
        [["--no-mmap"], ["--load-mode", "none"], ["--load-mode=none"], ["--no-direct-io"]],
        ids = ["no-mmap", "load-mode-none", "load-mode-none-equals", "no-direct-io"],
    )
    def test_the_narrowed_retry_keeps_the_mode_of_an_unmapped_respawn(
        self, tmp_path, monkeypatch, probe_env, extra_args
    ):
        """#25647: the mode is the user's choice on the respawn too, with a warning."""
        capture = {}
        first, retry = self._arch_retry_launches(
            tmp_path,
            monkeypatch,
            capture,
            model_bytes = 30 * 1024**3,
            intent_kwargs = {"extra_args": list(extra_args)},
        )

        assert _unmapped_tokens(first) == list(extra_args), f"the fitting launch changed: {first}"
        assert _unmapped_tokens(retry) == list(extra_args), f"the respawn lost its mode: {retry}"
        assert "kept the load mode you chose" in (capture["backend"].last_load_warning or "")

    def test_the_narrowed_retry_maps_what_windows_cannot_commit(
        self, tmp_path, monkeypatch, probe_env
    ):
        """Kept unmapped there, the respawn would fail part way through the load."""
        priced = []

        def _refusal(self, cmd, rows, *_a, **_kw):
            priced.append([row[0] for row in rows])
            return "no commit left" if priced[-1] == [1] else None

        monkeypatch.setattr(LlamaCppBackend, "_windows_host_commit_refusal", _refusal)
        capture: dict = {}
        first, retry = self._arch_retry_launches(
            tmp_path,
            monkeypatch,
            capture,
            model_bytes = 30 * 1024**3,
            intent_kwargs = {"extra_args": ["--no-mmap"]},
        )

        assert _unmapped_tokens(first) == ["--no-mmap"], first
        assert [1] in priced, priced
        assert not _unmapped_tokens(retry), retry
        assert "memory mapping instead" in (capture["backend"].last_load_warning or "")

    @pytest.mark.parametrize(
        "extra_args",
        [["--no-mmap"], ["--load-mode", "none"], ["--load-mode=none"], ["--no-direct-io"]],
        ids = ["no-mmap", "load-mode-none", "load-mode-none-equals", "no-direct-io"],
    )
    def test_a_narrowed_retry_that_fits_keeps_the_mode_it_was_given(
        self, tmp_path, monkeypatch, probe_env, extra_args
    ):
        """Control: a 4000 MiB survivor and 20 GB host hold the model, so both argvs keep the
        unmapped mode."""
        capture = {}
        first, retry = self._arch_retry_launches(
            tmp_path,
            monkeypatch,
            capture,
            model_bytes = 2 * 1024**3,
            intent_kwargs = {"extra_args": list(extra_args)},
        )

        assert _unmapped_tokens(first) == list(extra_args), f"the first launch changed: {first}"
        assert _unmapped_tokens(retry) == list(extra_args), f"the respawn changed: {retry}"
        assert capture["backend"].last_load_warning is None

    def test_the_opt_out_silences_the_warning_of_an_unmapped_respawn(
        self, tmp_path, monkeypatch, probe_env
    ):
        """UNSLOTH_ALLOW_HOST_OFFLOAD hides the retry's warning and leaves the
        respawn's load mode alone."""
        monkeypatch.setenv("UNSLOTH_ALLOW_HOST_OFFLOAD", "1")
        capture = {}
        _first, retry = self._arch_retry_launches(
            tmp_path,
            monkeypatch,
            capture,
            model_bytes = 30 * 1024**3,
            intent_kwargs = {"extra_args": ["--no-mmap"]},
        )

        assert _unmapped_tokens(retry) == ["--no-mmap"], retry
        assert capture["backend"].last_load_warning is None


def _unmapped_tokens(cmd):
    """Lists the no-mmap and no-direct-io tokens in a cmd; copied from the placement test, not imported."""
    out = []
    for i, token in enumerate(cmd):
        if token in ("--no-mmap", "-no-mmap", "--no-direct-io", "-ndio"):
            out.append(token)
        elif token in ("--load-mode", "-lm") and i + 1 < len(cmd):
            if cmd[i + 1].strip().lower() in ("none", "mlock"):
                out.extend([token, cmd[i + 1]])
        elif token.split("=", 1)[0] in ("--load-mode", "-lm") and "=" in token:
            if token.split("=", 1)[1].strip().lower() in ("none", "mlock"):
                out.append(token)
    return out


class TestManualSplitLaunchesRespectTheGate:
    """Manual split env re-emits the whole visible set, handing the child a card the gate dropped."""

    def _manual_split(
        self,
        monkeypatch,
        tmp_path,
        targets,
        *,
        devices,
        capture = None,
        backend = None,
        tensor_split = (1.0, 1.0),
        gpu_layers = 20,
        tensor_parallel = False,
    ):
        _apply_os(monkeypatch, "linux", is_rocm = True)
        torch = _fake_torch(devices, vendor = "amd")
        return _run_auto_load(
            monkeypatch,
            tmp_path,
            torch,
            targets,
            returncode = None,
            capture = capture,
            backend = backend,
            intent_kwargs = {
                "gpu_memory_mode": "manual",
                "gpu_layers": gpu_layers,
                "tensor_split": tensor_split,
                "tensor_parallel": tensor_parallel,
            },
        )

    def test_the_dropped_ratio_is_recorded_for_the_duplicate_load_check(
        self, tmp_path, monkeypatch, probe_env
    ):
        """Record a dropped split ratio, or the duplicate check respawns the server on Apply."""
        capture: dict = {}
        self._manual_split(
            monkeypatch,
            tmp_path,
            GFX103X,
            devices = [
                _device("gfx1030", free_mib = 12049),
                _device("gfx1036", free_mib = 12176),
            ],
            capture = capture,
        )
        backend = capture["backend"]
        assert backend._tensor_split is None
        assert backend._arch_gate_dropped_tensor_split == (1.0, 1.0)

    def test_a_covered_host_records_no_drop(self, tmp_path, monkeypatch, probe_env):
        """Recorded only when the gate drops a card; a covered host keeps the ratio live and records
        nothing."""
        capture: dict = {}
        self._manual_split(
            monkeypatch,
            tmp_path,
            GFX103X,
            devices = [
                _device("gfx1030", free_mib = 12049),
                _device("gfx1031", free_mib = 12176),
            ],
            capture = capture,
        )
        backend = capture["backend"]
        assert list(backend._tensor_split) == [1.0, 1.0]
        assert backend._arch_gate_dropped_tensor_split is None

    def test_a_later_load_does_not_inherit_the_dropped_ratio(
        self, tmp_path, monkeypatch, probe_env
    ):
        """The recorded split excuse must clear on the next load, or a later Apply silently does nothing."""
        capture: dict = {}
        self._manual_split(
            monkeypatch,
            tmp_path,
            GFX103X,
            devices = [
                _device("gfx1030", free_mib = 12049),
                _device("gfx1036", free_mib = 12176),
            ],
            capture = capture,
        )
        backend = capture["backend"]
        assert backend._arch_gate_dropped_tensor_split == (1.0, 1.0)
        self._manual_split(
            monkeypatch,
            tmp_path,
            GFX103X,
            devices = [
                _device("gfx1030", free_mib = 12049),
                _device("gfx1031", free_mib = 12176),
            ],
            backend = backend,
            tensor_split = None,
            gpu_layers = 21,  # differs, so this really relaunches rather than dedupes
        )
        assert backend._tensor_split is None
        assert backend._arch_gate_dropped_tensor_split is None

    def test_the_dropped_tensor_mode_is_recorded_too(self, tmp_path, monkeypatch, probe_env):
        """The dropped tensor mode must be recorded too, or every Apply reloads the same multi-GB model."""
        capture: dict = {}
        self._manual_split(
            monkeypatch,
            tmp_path,
            GFX103X,
            devices = [
                _device("gfx1030", free_mib = 12049),
                _device("gfx1036", free_mib = 12176),
            ],
            capture = capture,
            tensor_parallel = True,
        )
        backend = capture["backend"]
        assert backend._tensor_parallel is False
        assert backend._arch_gate_dropped_tensor_parallel is True

    def test_a_covered_host_records_no_mode_drop(self, tmp_path, monkeypatch, probe_env):
        """An unearned mode-drop record would dedupe a genuine layer-to-tensor change away."""
        capture: dict = {}
        self._manual_split(
            monkeypatch,
            tmp_path,
            GFX103X,
            devices = [
                _device("gfx1030", free_mib = 12049),
                _device("gfx1031", free_mib = 12176),
            ],
            capture = capture,
            tensor_parallel = True,
        )
        assert capture["backend"]._tensor_parallel is True
        assert capture["backend"]._arch_gate_dropped_tensor_parallel is False

    def test_a_forced_cpu_launch_records_both_drops(self, tmp_path, monkeypatch, probe_env):
        """The forced-CPU arm strips mode and ratio, so it records both drops; no other arm goes
        that far."""
        capture: dict = {}
        self._manual_split(
            monkeypatch,
            tmp_path,
            ["gfx908"],
            devices = [
                _device("gfx1030", free_mib = 12049),
                _device("gfx1036", free_mib = 12176),
            ],
            capture = capture,
            tensor_parallel = True,
        )
        backend = capture["backend"]
        assert backend._arch_gate_forced_cpu is True
        assert backend._tensor_parallel is False and backend._tensor_split is None
        assert backend._arch_gate_dropped_tensor_parallel is True
        assert backend._arch_gate_dropped_tensor_split == (1.0, 1.0)

    def test_a_narrowed_host_masks_and_drops_the_ratio(self, tmp_path, monkeypatch, probe_env):
        launches = self._manual_split(
            monkeypatch,
            tmp_path,
            GFX103X,
            devices = [
                _device("gfx1030", free_mib = 12049),
                _device("gfx1036", free_mib = 12176),
            ],
        )
        assert len(launches) == 1
        cmd, env = launches[0]
        # The mask re-indexes the survivor to ordinal 0, so a kept ratio weights the wrong device.
        assert "--tensor-split" not in cmd
        assert _visibility(env) == {"ROCR_VISIBLE_DEVICES": "0", "CUDA_VISIBLE_DEVICES": "0"}

    def test_a_covered_host_keeps_its_ratio_and_its_order_pin(
        self, tmp_path, monkeypatch, probe_env
    ):
        """The drop is the gate's doing. With every card covered the manual ratio
        survives untouched and the launch keeps the PCI order pin it always had."""
        launches = self._manual_split(
            monkeypatch,
            tmp_path,
            GFX103X,
            devices = [
                _device("gfx1030", free_mib = 12049),
                _device("gfx1031", free_mib = 12176),
            ],
        )
        assert len(launches) == 1
        cmd, env = launches[0]
        assert cmd[cmd.index("--tensor-split") + 1] == "1,1"
        assert env.get("CUDA_DEVICE_ORDER") == "PCI_BUS_ID"


class TestForcedCpuDropsTensorMode:
    """Forced-CPU launch must carry no split flags; tensor mode with no visible device aborts the server."""

    def test_the_forced_cpu_launch_carries_no_split_flags(self, tmp_path, monkeypatch, probe_env):
        _apply_os(monkeypatch, "linux", is_rocm = True)
        torch = _fake_torch(
            [_device("gfx1030", free_mib = 12049), _device("gfx1031", free_mib = 12176)],
            vendor = "amd",
        )
        capture: dict = {}
        launches = _run_auto_load(
            monkeypatch,
            tmp_path,
            torch,
            GFX120X,
            returncode = None,
            capture = capture,
            intent_kwargs = {
                "gpu_memory_mode": "manual",
                "gpu_layers": 20,
                "tensor_parallel": True,
            },
        )
        assert len(launches) == 1
        cmd, env = launches[0]
        assert _visibility(env) == {"HIP_VISIBLE_DEVICES": "-1", "CUDA_VISIBLE_DEVICES": "-1"}
        assert "--split-mode" not in cmd and "--tensor-split" not in cmd
        assert capture["backend"]._tensor_parallel is False

    def test_a_covered_host_keeps_tensor_mode(self, tmp_path, monkeypatch, probe_env):
        """Only the gate normalises tensor mode; manual launches are not blanket-dropped."""
        _apply_os(monkeypatch, "linux", is_rocm = True)
        torch = _fake_torch(
            [_device("gfx1030", free_mib = 12049), _device("gfx1031", free_mib = 12176)],
            vendor = "amd",
        )
        launches = _run_auto_load(
            monkeypatch,
            tmp_path,
            torch,
            GFX103X,
            returncode = None,
            intent_kwargs = {
                "gpu_memory_mode": "manual",
                "gpu_layers": 20,
                "tensor_parallel": True,
            },
        )
        cmd, _env = launches[0]
        assert cmd[cmd.index("--split-mode") + 1] == "tensor"


class TestGatedNarrowingDropsUnifiedMemory:
    """Unified memory is decided host-wide, so a discrete-only survivor mask must drop it."""

    def _apu_and_dgpu(self, monkeypatch):
        _apply_os(monkeypatch, "linux", is_rocm = True)
        monkeypatch.setattr(
            LlamaCppBackend, "_rocm_unified_memory_gpu_ids", staticmethod(lambda: {1})
        )
        monkeypatch.setattr(
            LlamaCppBackend, "_available_system_memory_mib", staticmethod(lambda: 60000)
        )
        return _fake_torch(
            [
                _device("gfx1030", free_mib = 12049),
                _device("gfx1151", free_mib = 40000, is_integrated = 1),
            ],
            vendor = "amd",
        )

    def test_a_fit_owned_narrowing_withdraws_it(self, tmp_path, monkeypatch, probe_env):
        torch = self._apu_and_dgpu(monkeypatch)
        launches = _run_auto_load(
            monkeypatch,
            tmp_path,
            torch,
            GFX103X,
            returncode = None,
            model_bytes = 400 * 1024**3,
        )
        assert len(launches) == 1
        _cmd, env = launches[0]
        assert _visibility(env) == {"ROCR_VISIBLE_DEVICES": "0", "CUDA_VISIBLE_DEVICES": "0"}
        assert "GGML_CUDA_ENABLE_UNIFIED_MEMORY" not in env

    def test_an_inherited_user_value_still_stands(self, tmp_path, monkeypatch, probe_env):
        """Withdrawal takes back only what this launch set, so a user's own value survives."""
        torch = self._apu_and_dgpu(monkeypatch)
        launches = _run_auto_load(
            monkeypatch,
            tmp_path,
            torch,
            GFX103X,
            returncode = None,
            model_bytes = 400 * 1024**3,
            env_extra = {"GGML_CUDA_ENABLE_UNIFIED_MEMORY": "1"},
        )
        _cmd, env = launches[0]
        assert env.get("GGML_CUDA_ENABLE_UNIFIED_MEMORY") == "1"

    def test_a_surviving_apu_keeps_it(self, tmp_path, monkeypatch, probe_env):
        """Only a narrowing to discrete cards drops unified memory; a surviving APU keeps it."""
        _apply_os(monkeypatch, "linux", is_rocm = True)
        monkeypatch.setattr(
            LlamaCppBackend, "_rocm_unified_memory_gpu_ids", staticmethod(lambda: {0})
        )
        monkeypatch.setattr(
            LlamaCppBackend, "_available_system_memory_mib", staticmethod(lambda: 60000)
        )
        torch = _fake_torch(
            [
                _device("gfx1151", free_mib = 40000, is_integrated = 1),
                _device("gfx1200", free_mib = 12049),
            ],
            vendor = "amd",
        )
        launches = _run_auto_load(
            monkeypatch,
            tmp_path,
            torch,
            ["gfx1151"],
            returncode = None,
            model_bytes = 400 * 1024**3,
            env_extra = {"UNSLOTH_ENABLE_UNIFIED_MEMORY": "1"},
        )
        _cmd, env = launches[0]
        assert _visibility(env) == {"ROCR_VISIBLE_DEVICES": "0", "CUDA_VISIBLE_DEVICES": "0"}
        assert env.get("GGML_CUDA_ENABLE_UNIFIED_MEMORY") == "1"


class TestGatedNarrowingDropsDeadTensorMode:
    """Narrowing to one survivor must drop --split-mode tensor too, or the MTP watchdog gets armed."""

    def _narrowed_tensor_load(
        self,
        monkeypatch,
        tmp_path,
        targets,
        *,
        devices,
        capture = None,
    ):
        _apply_os(monkeypatch, "linux", is_rocm = True)
        torch = _fake_torch(devices, vendor = "amd")
        return _run_auto_load(
            monkeypatch,
            tmp_path,
            torch,
            targets,
            returncode = None,
            capture = capture,
            intent_kwargs = {
                "gpu_memory_mode": "manual",
                "gpu_layers": 20,
                "tensor_parallel": True,
            },
        )

    def test_one_survivor_drops_split_mode_tensor(self, tmp_path, monkeypatch, probe_env):
        capture: dict = {}
        launches = self._narrowed_tensor_load(
            monkeypatch,
            tmp_path,
            GFX103X,
            devices = [
                _device("gfx1030", free_mib = 12049),
                _device("gfx1036", free_mib = 12176),
            ],
            capture = capture,
        )
        assert len(launches) == 1
        cmd, env = launches[0]
        assert _visibility(env) == {"ROCR_VISIBLE_DEVICES": "0", "CUDA_VISIBLE_DEVICES": "0"}
        assert "--split-mode" not in cmd and "-sm" not in cmd
        assert capture["backend"]._tensor_parallel is False

    def test_two_survivors_keep_it(self, tmp_path, monkeypatch, probe_env):
        """Two surviving cards still split by tensor; a one-card narrowing drops tensor mode."""
        capture: dict = {}
        launches = self._narrowed_tensor_load(
            monkeypatch,
            tmp_path,
            GFX103X,
            devices = [
                _device("gfx1030", free_mib = 12049),
                _device("gfx1031", free_mib = 12176),
                _device("gfx1036", free_mib = 30000),
            ],
            capture = capture,
        )
        cmd, env = launches[0]
        assert _visibility(env) == {"ROCR_VISIBLE_DEVICES": "0,1", "CUDA_VISIBLE_DEVICES": "0,1"}
        assert cmd[cmd.index("--split-mode") + 1] == "tensor"
        assert capture["backend"]._tensor_parallel is True


class TestGatedNarrowingRechecksTheApuRamGuard:
    """Preflight must price the narrowed survivor, not an uncovered APU the gate removed from the launch."""

    def _apu_and_dgpu(
        self,
        monkeypatch,
        *,
        avail_mib = 8000,
    ):
        _apply_os(monkeypatch, "linux", is_rocm = True)
        monkeypatch.setattr(
            LlamaCppBackend, "_rocm_unified_memory_gpu_ids", staticmethod(lambda: {1})
        )
        monkeypatch.setattr(
            LlamaCppBackend, "_available_system_memory_mib", staticmethod(lambda: avail_mib)
        )
        return _fake_torch(
            [
                _device("gfx1030", free_mib = 12049),
                _device("gfx1151", free_mib = 40000, is_integrated = 1),
            ],
            vendor = "amd",
        )

    @staticmethod
    def _shortfall_stub(calls):
        # Counted, not raised: the launch path's except-Exception would swallow an AssertionError.
        def _shortfall(model_size_bytes, avail_mib, *_a, **_kw):
            calls.append((model_size_bytes, avail_mib))
            return "This model needs about 20 GB but only about 8 GB of memory is available."

        return _shortfall

    def test_a_discrete_survivor_waives_the_refusal(self, tmp_path, monkeypatch, probe_env):
        torch = self._apu_and_dgpu(monkeypatch)
        calls: list = []
        capture: dict = {}
        launches = _run_auto_load(
            monkeypatch,
            tmp_path,
            torch,
            GFX103X,
            returncode = None,
            model_bytes = 20 * 1024**3,
            capture = capture,
            apu_ram_stub = self._shortfall_stub(calls),
        )
        assert len(calls) == 1, f"the RAM guard ran {len(calls)} times, expected once"
        assert capture.get("error") is None, capture.get("error")
        assert len(launches) == 1, "the load was refused for a device it never uses"
        _cmd, env = launches[0]
        assert _visibility(env) == {"ROCR_VISIBLE_DEVICES": "0", "CUDA_VISIBLE_DEVICES": "0"}

    def test_a_surviving_apu_still_warns(self, tmp_path, monkeypatch, probe_env):
        """The waiver needs every survivor discrete; an APU left in play keeps the warning."""
        torch = self._apu_and_dgpu(monkeypatch)
        calls: list = []
        capture: dict = {}
        launches = _run_auto_load(
            monkeypatch,
            tmp_path,
            torch,
            [*GFX103X, "gfx1151"],
            returncode = None,
            model_bytes = 20 * 1024**3,
            capture = capture,
            apu_ram_stub = self._shortfall_stub(calls),
        )
        assert len(calls) == 1, f"the RAM guard ran {len(calls)} times, expected once"
        assert launches, "the oversized APU load never reached the child"
        assert "only about 8 GB" in (capture["backend"].last_load_warning or "")

    def test_the_forced_cpu_host_still_warns(self, tmp_path, monkeypatch, probe_env):
        """Gated-out cards mean RAM-resident weights; the shortfall warning still prices them."""
        torch = self._apu_and_dgpu(monkeypatch)
        calls: list = []
        capture: dict = {}
        launches = _run_auto_load(
            monkeypatch,
            tmp_path,
            torch,
            GFX120X,
            returncode = None,
            model_bytes = 20 * 1024**3,
            capture = capture,
            apu_ram_stub = self._shortfall_stub(calls),
        )
        assert len(calls) == 1, f"the RAM guard ran {len(calls)} times, expected once"
        assert launches, "the oversized CPU-bound load never reached the child"
        assert "only about 8 GB" in (capture["backend"].last_load_warning or "")


class TestArchCrashRetryOntoAnApu:
    """A respawn onto an APU must set GGML_CUDA_ENABLE_UNIFIED_MEMORY, which the first launch skipped."""

    def _dgpu_then_apu(self, monkeypatch):
        # APU is device 1: the dGPU is pinned first, so the retry hands back exactly the APU.
        _apply_os(monkeypatch, "linux", is_rocm = True)
        monkeypatch.setattr(
            LlamaCppBackend, "_rocm_unified_memory_gpu_ids", staticmethod(lambda: {1})
        )
        monkeypatch.setattr(
            LlamaCppBackend, "_available_system_memory_mib", staticmethod(lambda: 60000)
        )
        return _fake_torch(
            [
                _device("gfx1030", free_mib = 40000),
                _device("gfx1151", free_mib = 12000, total_bytes = 8 * GIB, is_integrated = 1),
            ],
            vendor = "amd",
        )

    def test_retry_onto_an_apu_sets_unified_memory_env(self, tmp_path, monkeypatch, probe_env):
        torch = self._dgpu_then_apu(monkeypatch)
        launches = _run_auto_load(
            monkeypatch,
            tmp_path,
            torch,
            None,
            returncode = 1,
            output = "ROCm error: device kernel image is invalid",
            model_bytes = 10 * GIB,
        )
        assert "GGML_CUDA_ENABLE_UNIFIED_MEMORY" not in launches[0][1]
        _retry = [env for _c, env in launches if env.get("ROCR_VISIBLE_DEVICES") == "1"]
        assert _retry, "the arch-crash retry did not fire"
        assert all(env.get("GGML_CUDA_ENABLE_UNIFIED_MEMORY") == "1" for env in _retry)


class TestUnifiedMemoryOptOut:
    """Opting out must remove GGML_CUDA_ENABLE_UNIFIED_MEMORY; ggml checks presence, so "0" is still on."""

    def _strix_halo(
        self,
        monkeypatch,
        os_key = "linux",
    ):
        _apply_os(monkeypatch, os_key, is_rocm = True)
        monkeypatch.setattr(
            LlamaCppBackend, "_rocm_unified_memory_gpu_ids", staticmethod(lambda: {0})
        )
        monkeypatch.setattr(
            LlamaCppBackend, "_available_system_memory_mib", staticmethod(lambda: 60000)
        )
        return _fake_torch(
            [_device("gfx1151", free_mib = 47000, is_integrated = 1)],
            vendor = "amd",
        )

    def _load(
        self,
        tmp_path,
        monkeypatch,
        env_extra = None,
        model_bytes = 40 * GIB,
        backend = None,
        extra_args = None,
        returncode = None,
        output = "",
        intent_extra = None,
        mmproj_bytes = 0,
        server_caps = None,
        os_key = "linux",
    ):
        backend = backend or LlamaCppBackend()
        backend._n_layers = 8
        intent_kwargs = {"gpu_memory_mode": "manual", "gpu_layers": 9}
        if extra_args:
            intent_kwargs["extra_args"] = list(extra_args)
        intent_kwargs.update(intent_extra or {})
        return _run_auto_load(
            monkeypatch,
            tmp_path,
            self._strix_halo(monkeypatch, os_key),
            None,
            returncode = returncode,
            output = output,
            env_extra = env_extra,
            model_bytes = model_bytes,
            backend = backend,
            intent_kwargs = intent_kwargs,
            mmproj_bytes = mmproj_bytes,
            server_caps = server_caps,
        )

    def test_a_forced_full_offload_that_outgrows_the_carve_out_gets_it(
        self, tmp_path, monkeypatch, probe_env
    ):
        """Baseline: #5301 added the variable for exactly this hardware."""
        _cmd, env = self._load(tmp_path, monkeypatch)[0]
        assert "--gpu-layers" in _cmd and _cmd[_cmd.index("--gpu-layers") + 1] == "9"
        assert env.get("GGML_CUDA_ENABLE_UNIFIED_MEMORY") == "1"

    def test_weights_that_fit_the_carve_out_keep_it_unset(self, tmp_path, monkeypatch, probe_env):
        """Managed pages fault Qwen3.8-Flash-Next on Linux gfx1151 (#10330)."""
        _cmd, env = self._load(tmp_path, monkeypatch, model_bytes = 20 * GIB)[0]
        assert "GGML_CUDA_ENABLE_UNIFIED_MEMORY" not in env

    def test_the_enable_switch_takes_it_for_a_fitting_model(self, tmp_path, monkeypatch, probe_env):
        _cmd, env = self._load(
            tmp_path, monkeypatch, {"UNSLOTH_ENABLE_UNIFIED_MEMORY": "1"}, model_bytes = 20 * GIB
        )[0]
        assert env.get("GGML_CUDA_ENABLE_UNIFIED_MEMORY") == "1"

    def test_a_manual_partial_placement_never_takes_it(self, tmp_path, monkeypatch, probe_env):
        launches = _run_auto_load(
            monkeypatch,
            tmp_path,
            self._strix_halo(monkeypatch),
            None,
            returncode = None,
            model_bytes = 400 * GIB,
            intent_kwargs = {"gpu_memory_mode": "manual", "gpu_layers": 1},
        )
        _cmd, env = launches[0]
        assert "--gpu-layers" in _cmd and _cmd[_cmd.index("--gpu-layers") + 1] == "1"
        assert "GGML_CUDA_ENABLE_UNIFIED_MEMORY" not in env

    def test_the_fitter_owning_the_layer_count_never_takes_it(
        self, tmp_path, monkeypatch, probe_env
    ):
        launches = _run_auto_load(
            monkeypatch,
            tmp_path,
            self._strix_halo(monkeypatch),
            None,
            returncode = None,
            model_bytes = 400 * GIB,
        )
        _cmd, env = launches[0]
        assert "--fit" in _cmd and _cmd[_cmd.index("--fit") + 1] == "on"
        assert "GGML_CUDA_ENABLE_UNIFIED_MEMORY" not in env

    def _auto_mode_with(
        self,
        tmp_path,
        monkeypatch,
        *,
        extra_args = None,
        env_extra = None,
    ):
        backend = LlamaCppBackend()
        backend._n_layers = 8
        return _run_auto_load(
            monkeypatch,
            tmp_path,
            self._strix_halo(monkeypatch),
            None,
            returncode = None,
            model_bytes = 40 * GIB,
            backend = backend,
            intent_kwargs = {"extra_args": list(extra_args or [])},
            env_extra = env_extra,
        )[0]

    def test_a_user_count_above_the_block_count_stands_under_the_fitter(
        self, tmp_path, monkeypatch, probe_env
    ):
        _cmd, env = self._auto_mode_with(tmp_path, monkeypatch, extra_args = ["--gpu-layers", "9"])
        assert "--fit" in _cmd and _cmd[_cmd.index("--fit") + 1] == "on"
        assert env.get("GGML_CUDA_ENABLE_UNIFIED_MEMORY") == "1"

    def test_an_inherited_count_above_the_block_count_stands_too(
        self, tmp_path, monkeypatch, probe_env
    ):
        _cmd, env = self._auto_mode_with(
            tmp_path, monkeypatch, env_extra = {"LLAMA_ARG_N_GPU_LAYERS": "9"}
        )
        assert env.get("GGML_CUDA_ENABLE_UNIFIED_MEMORY") == "1"

    def test_a_user_minus_one_still_leaves_the_fitter_in_charge(
        self, tmp_path, monkeypatch, probe_env
    ):
        _cmd, env = self._auto_mode_with(tmp_path, monkeypatch, extra_args = ["-ngl", "-1"])
        assert "GGML_CUDA_ENABLE_UNIFIED_MEMORY" not in env

    def test_a_user_fit_off_with_no_count_is_a_full_offload(self, tmp_path, monkeypatch, probe_env):
        _cmd, env = self._auto_mode_with(tmp_path, monkeypatch, extra_args = ["--fit", "off"])
        assert "--gpu-layers" not in _cmd and "-ngl" not in _cmd
        assert _cmd[len(_cmd) - 1 - _cmd[::-1].index("--fit") + 1] == "off"
        assert env.get("GGML_CUDA_ENABLE_UNIFIED_MEMORY") == "1"

    def test_a_user_fit_off_with_a_partial_count_is_not(self, tmp_path, monkeypatch, probe_env):
        _cmd, env = self._auto_mode_with(
            tmp_path, monkeypatch, extra_args = ["--fit", "off", "--gpu-layers", "4"]
        )
        assert "GGML_CUDA_ENABLE_UNIFIED_MEMORY" not in env

    def test_a_user_count_below_the_block_count_never_takes_it(
        self, tmp_path, monkeypatch, probe_env
    ):
        _cmd, env = self._auto_mode_with(tmp_path, monkeypatch, extra_args = ["--gpu-layers", "4"])
        assert "GGML_CUDA_ENABLE_UNIFIED_MEMORY" not in env

    def _with_unloaded_mtp_blocks(self, excluded_bytes):
        backend = LlamaCppBackend()
        backend._nextn_predict_layers = 1
        backend._tensor_spill_layout = lambda _path, **_kw: (
            None
            if excluded_bytes is None
            else types.SimpleNamespace(excluded_block_bytes = excluded_bytes)
        )
        return backend

    def test_unloaded_mtp_blocks_are_not_priced(self, tmp_path, monkeypatch, probe_env):
        _cmd, env = self._load(
            tmp_path, monkeypatch, backend = self._with_unloaded_mtp_blocks(10 * GIB)
        )[0]
        assert "GGML_CUDA_ENABLE_UNIFIED_MEMORY" not in env

    def test_unloaded_mtp_blocks_still_leave_an_oversized_base(
        self, tmp_path, monkeypatch, probe_env
    ):
        _cmd, env = self._load(
            tmp_path, monkeypatch, backend = self._with_unloaded_mtp_blocks(4 * GIB)
        )[0]
        assert env.get("GGML_CUDA_ENABLE_UNIFIED_MEMORY") == "1"

    def test_the_drafterless_retry_reprices_without_the_mtp_blocks(
        self, tmp_path, monkeypatch, probe_env
    ):
        launches = self._load(
            tmp_path,
            monkeypatch,
            backend = self._with_unloaded_mtp_blocks(10 * GIB),
            extra_args = ["--spec-type", "draft-mtp"],
            returncode = 1,
            output = "failed to create llama_context",
        )
        first_cmd, first_env = launches[0]
        assert "draft-mtp" in first_cmd, first_cmd
        assert first_env.get("GGML_CUDA_ENABLE_UNIFIED_MEMORY") == "1"
        retries = [(c, e) for c, e in launches if "--spec-default" in c and "draft-mtp" not in c]
        assert retries, [c for c, _e in launches]
        assert all("GGML_CUDA_ENABLE_UNIFIED_MEMORY" not in e for _c, e in retries)

    def _with_layout(self, **fields):
        backend = LlamaCppBackend()
        backend._tensor_spill_layout = lambda _path, **_kw: _priced_layout(**fields)
        return backend

    def test_cpu_pinned_embeddings_are_not_priced(self, tmp_path, monkeypatch, probe_env):
        _cmd, env = self._load(
            tmp_path, monkeypatch, backend = self._with_layout(token_embd_bytes = 10 * GIB)
        )[0]
        assert "GGML_CUDA_ENABLE_UNIFIED_MEMORY" not in env

    def test_tied_embeddings_still_reach_the_device(self, tmp_path, monkeypatch, probe_env):
        _cmd, env = self._load(
            tmp_path,
            monkeypatch,
            backend = self._with_layout(token_embd_bytes = 10 * GIB, lm_head_bytes = 0),
        )[0]
        assert env.get("GGML_CUDA_ENABLE_UNIFIED_MEMORY") == "1"

    def test_small_embeddings_leave_an_oversized_base(self, tmp_path, monkeypatch, probe_env):
        _cmd, env = self._load(
            tmp_path, monkeypatch, backend = self._with_layout(token_embd_bytes = 4 * GIB)
        )[0]
        assert env.get("GGML_CUDA_ENABLE_UNIFIED_MEMORY") == "1"

    def test_an_incomplete_layout_cannot_price_the_file(self, tmp_path, monkeypatch, probe_env):
        _cmd, env = self._load(tmp_path, monkeypatch, backend = self._with_layout(complete = False))[0]
        assert "GGML_CUDA_ENABLE_UNIFIED_MEMORY" not in env

    _PROJECTOR_OOM = (
        "ggml_backend_cuda_buffer_type_alloc_buffer: allocating 4096.00 MiB on "
        "device 0: cudaMalloc failed: out of memory"
    )

    def _vision_launches(
        self,
        tmp_path,
        monkeypatch,
        server_caps = None,
        env_extra = None,
        os_key = "linux",
    ):
        """30 GiB base + 4 GiB projector outgrow the 32 GiB carve-out; the base does not."""
        launches = self._load(
            tmp_path,
            monkeypatch,
            model_bytes = 30 * GIB,
            mmproj_bytes = 4 * GIB,
            intent_extra = {"is_vision": True, "mmproj_path": str(tmp_path / "mmproj.gguf")},
            server_caps = server_caps,
            os_key = os_key,
            env_extra = env_extra,
            returncode = 1,
            output = self._PROJECTOR_OOM,
        )
        first_cmd, first_env = launches[0]
        assert "--mmproj" in first_cmd and "--no-mmproj-offload" not in first_cmd, first_cmd
        assert first_env.get("GGML_CUDA_ENABLE_UNIFIED_MEMORY") == "1"
        return launches

    def test_the_cpu_projector_retry_reprices_without_its_bytes(
        self, tmp_path, monkeypatch, probe_env
    ):
        launches = self._vision_launches(
            tmp_path, monkeypatch, server_caps = {"supports_no_mmproj_offload": True}
        )
        cpu_pinned = [e for c, e in launches if "--no-mmproj-offload" in c]
        assert cpu_pinned, [c for c, _e in launches]
        assert all("GGML_CUDA_ENABLE_UNIFIED_MEMORY" not in e for e in cpu_pinned)

    @pytest.mark.parametrize("os_key", ["linux", "windows"])
    @pytest.mark.parametrize("inherited", [False, True])
    def test_the_text_only_retry_reprices_without_the_projector(
        self, tmp_path, monkeypatch, probe_env, os_key, inherited
    ):
        flag = "GGML_CUDA_ENABLE_UNIFIED_MEMORY"
        launches = self._vision_launches(
            tmp_path, monkeypatch, os_key = os_key, env_extra = {flag: "1"} if inherited else {}
        )
        text_only = [e for c, e in launches if "--mmproj" not in c]
        assert text_only, [c for c, _e in launches]
        assert all(e.get(flag) == ("1" if inherited else None) for e in text_only)

    def test_an_inherited_projector_outlives_the_text_only_retry(
        self, tmp_path, monkeypatch, probe_env
    ):
        inherited = tmp_path / "inherited-mmproj.gguf"
        inherited.write_bytes(b"GGUF")
        launches = self._load(
            tmp_path,
            monkeypatch,
            env_extra = {"LLAMA_ARG_MMPROJ": str(inherited)},
            model_bytes = 30 * GIB,
            mmproj_bytes = 4 * GIB,
            intent_extra = {"is_vision": True, "mmproj_path": str(tmp_path / "mmproj.gguf")},
            returncode = 1,
            output = self._PROJECTOR_OOM,
        )
        first_cmd, first_env = launches[0]
        assert "--mmproj" in first_cmd, first_cmd
        assert first_env.get("GGML_CUDA_ENABLE_UNIFIED_MEMORY") == "1"
        text_only = [e for c, e in launches if "--mmproj" not in c]
        assert text_only, [c for c, _e in launches]
        assert all(e.get("LLAMA_ARG_MMPROJ") == str(inherited) for e in text_only)
        assert all(e.get("GGML_CUDA_ENABLE_UNIFIED_MEMORY") == "1" for e in text_only)

    def test_a_sidecar_drafter_displaces_the_embedded_head(self, tmp_path, monkeypatch, probe_env):
        sidecar = tmp_path / "draft.gguf"
        sidecar.write_bytes(b"GGUF")
        _cmd, env = self._load(
            tmp_path,
            monkeypatch,
            backend = self._with_unloaded_mtp_blocks(10 * GIB),
            extra_args = ["--spec-type", "draft-mtp", "-md", str(sidecar)],
        )[0]
        assert "GGML_CUDA_ENABLE_UNIFIED_MEMORY" not in env

    def test_an_unreadable_tensor_table_cannot_price_the_blocks(
        self, tmp_path, monkeypatch, probe_env
    ):
        _cmd, env = self._load(tmp_path, monkeypatch, backend = self._with_unloaded_mtp_blocks(None))[
            0
        ]
        assert "GGML_CUDA_ENABLE_UNIFIED_MEMORY" not in env

    def test_the_disable_switch_beats_the_enable_switch(self, tmp_path, monkeypatch, probe_env):
        _cmd, env = self._load(
            tmp_path,
            monkeypatch,
            {"UNSLOTH_ENABLE_UNIFIED_MEMORY": "1", "UNSLOTH_DISABLE_UNIFIED_MEMORY": "1"},
        )[0]
        assert "GGML_CUDA_ENABLE_UNIFIED_MEMORY" not in env

    @pytest.mark.parametrize("value", ["0", "", "false", "FALSE", "no", "off", " 0 "])
    def test_a_falsy_user_value_is_not_passed_through(
        self, tmp_path, monkeypatch, probe_env, value
    ):
        """setdefault kept the user's "0", which ggml then read as enabled."""
        _cmd, env = self._load(tmp_path, monkeypatch, {"GGML_CUDA_ENABLE_UNIFIED_MEMORY": value})[0]
        assert "GGML_CUDA_ENABLE_UNIFIED_MEMORY" not in env

    @pytest.mark.parametrize("value", ["1", "2", "true", "on"])
    def test_a_truthy_user_value_still_wins(self, tmp_path, monkeypatch, probe_env, value):
        """Only off spellings are intercepted; anything else passes through."""
        _cmd, env = self._load(tmp_path, monkeypatch, {"GGML_CUDA_ENABLE_UNIFIED_MEMORY": value})[0]
        assert env.get("GGML_CUDA_ENABLE_UNIFIED_MEMORY") == value

    def test_the_disable_switch_keeps_it_unset(self, tmp_path, monkeypatch, probe_env):
        """The switch users can find, mirroring UNSLOTH_DISABLE_DC_TUNING."""
        _cmd, env = self._load(tmp_path, monkeypatch, {"UNSLOTH_DISABLE_UNIFIED_MEMORY": "1"})[0]
        assert "GGML_CUDA_ENABLE_UNIFIED_MEMORY" not in env

    def test_the_disable_switch_also_clears_an_inherited_value(
        self, tmp_path, monkeypatch, probe_env
    ):
        """The switch has to beat a stale inherited "1" too."""
        _cmd, env = self._load(
            tmp_path,
            monkeypatch,
            {"UNSLOTH_DISABLE_UNIFIED_MEMORY": "1", "GGML_CUDA_ENABLE_UNIFIED_MEMORY": "1"},
        )[0]
        assert "GGML_CUDA_ENABLE_UNIFIED_MEMORY" not in env

    def test_a_non_one_disable_value_does_nothing(self, tmp_path, monkeypatch, probe_env):
        """Exact "1", like the DC switch: firing on any value is the same trap."""
        _cmd, env = self._load(tmp_path, monkeypatch, {"UNSLOTH_DISABLE_UNIFIED_MEMORY": "0"})[0]
        assert env.get("GGML_CUDA_ENABLE_UNIFIED_MEMORY") == "1"

    def test_the_opt_out_survives_a_retry_onto_an_apu(self, tmp_path, monkeypatch, probe_env):
        """The retry re-adds the variable on an APU; it must not undo the opt-out."""
        _apply_os(monkeypatch, "linux", is_rocm = True)
        monkeypatch.setattr(
            LlamaCppBackend, "_rocm_unified_memory_gpu_ids", staticmethod(lambda: {1})
        )
        monkeypatch.setattr(
            LlamaCppBackend, "_available_system_memory_mib", staticmethod(lambda: 60000)
        )
        torch = _fake_torch(
            [
                _device("gfx1030", free_mib = 40000),
                _device("gfx1151", free_mib = 12000, is_integrated = 1),
            ],
            vendor = "amd",
        )
        launches = _run_auto_load(
            monkeypatch,
            tmp_path,
            torch,
            None,
            returncode = 1,
            output = "ROCm error: device kernel image is invalid",
            env_extra = {"UNSLOTH_DISABLE_UNIFIED_MEMORY": "1"},
        )
        _retry = [env for _c, env in launches if env.get("ROCR_VISIBLE_DEVICES") == "1"]
        assert _retry, "the arch-crash retry did not fire"
        assert all("GGML_CUDA_ENABLE_UNIFIED_MEMORY" not in env for _c, env in launches)


class TestArchCrashRetryDropsDeadTensorMode:
    """Narrowing to one device makes --split-mode tensor a no-op still REPORTED as
    active: tensor_parallel drives the UI and the MTP crash watchdog. Dropping
    --tensor-split alone left both behind (#7624)."""

    def test_a_single_gpu_retry_drops_split_mode_tensor(self, tmp_path, monkeypatch, probe_env):
        _apply_os(monkeypatch, "linux", is_rocm = True)
        # Both cards selected, so the retry falls back to dropping the unified-memory one.
        monkeypatch.setattr(
            LlamaCppBackend, "_rocm_unified_memory_gpu_ids", staticmethod(lambda: {0})
        )
        monkeypatch.setattr(
            LlamaCppBackend, "_available_system_memory_mib", staticmethod(lambda: 60000)
        )
        torch = _fake_torch(
            [
                _device("gfx1151", free_mib = 40000, is_integrated = 1),
                _device("gfx1030", free_mib = 30000),
            ],
            vendor = "amd",
        )
        launches = _run_auto_load(
            monkeypatch,
            tmp_path,
            torch,
            None,
            returncode = 1,
            output = "ROCm error: device kernel image is invalid",
            intent_kwargs = {"tensor_parallel": True},
        )
        _retry = [cmd for cmd, env in launches if env.get("ROCR_VISIBLE_DEVICES") == "1"]
        assert _retry, "the arch-crash retry did not fire"
        for cmd in _retry:
            _modes = [
                cmd[i + 1]
                for i, tok in enumerate(cmd)
                if tok in ("--split-mode", "-sm") and i + 1 < len(cmd)
            ]
            assert "tensor" not in _modes, f"the narrowed respawn kept tensor mode: {cmd}"

    def test_the_retry_records_what_it_normalized(self, tmp_path, monkeypatch, probe_env):
        """The reactive retry records what it normalized, or every identical Apply reads the server
        as new."""
        _apply_os(monkeypatch, "linux", is_rocm = True)
        monkeypatch.setattr(
            LlamaCppBackend, "_rocm_unified_memory_gpu_ids", staticmethod(lambda: {0})
        )
        monkeypatch.setattr(
            LlamaCppBackend, "_available_system_memory_mib", staticmethod(lambda: 60000)
        )
        capture: dict = {}
        _run_auto_load(
            monkeypatch,
            tmp_path,
            _fake_torch(
                [
                    _device("gfx1151", free_mib = 40000, is_integrated = 1),
                    _device("gfx1030", free_mib = 30000),
                ],
                vendor = "amd",
            ),
            None,
            returncode = 1,
            output = "ROCm error: device kernel image is invalid",
            capture = capture,
            intent_kwargs = {"tensor_parallel": True},
        )
        backend = capture["backend"]
        assert backend._tensor_parallel is False
        assert backend._arch_gate_dropped_tensor_parallel is True


class TestArchCrashRetryRechecksTheApuRamGuard:
    """The APU RAM guard must re-run on an arch-crash respawn, or an oversized load gets OOM-killed."""

    def _dgpu_then_apu(self, monkeypatch):
        # APU is device 1: the dGPU is pinned first, so the retry hands back exactly the APU.
        _apply_os(monkeypatch, "linux", is_rocm = True)
        monkeypatch.setattr(
            LlamaCppBackend, "_rocm_unified_memory_gpu_ids", staticmethod(lambda: {1})
        )
        monkeypatch.setattr(
            LlamaCppBackend, "_available_system_memory_mib", staticmethod(lambda: 8000)
        )
        return _fake_torch(
            [
                _device("gfx1030", free_mib = 40000),
                _device("gfx1151", free_mib = 12000, is_integrated = 1),
            ],
            vendor = "amd",
        )

    def test_an_oversized_model_is_respawned_with_a_warning(self, tmp_path, monkeypatch, probe_env):
        torch = self._dgpu_then_apu(monkeypatch)
        # Counted, not raised: the launch path's except-Exception would swallow an AssertionError.
        calls: list = []

        def _shortfall(model_size_bytes, avail_mib, *_a, **_kw):
            calls.append((model_size_bytes, avail_mib))
            return "This model needs about 20 GB but only about 8 GB is available."

        capture: dict = {}
        launches = _run_auto_load(
            monkeypatch,
            tmp_path,
            torch,
            None,
            returncode = 1,
            output = "ROCm error: device kernel image is invalid",
            model_bytes = 20 * 1024**3,
            capture = capture,
            apu_ram_stub = _shortfall,
        )
        assert launches, "the first spawn never ran"
        assert len(calls) == 1, f"the RAM guard ran {len(calls)} times, expected once"
        assert calls[0][0] == 20 * 1024**3
        assert "only about 8 GB" in (capture["backend"].last_load_warning or "")

    def test_a_model_that_fits_still_retries_onto_the_apu(self, tmp_path, monkeypatch, probe_env):
        """A shortfall warns but never blocks the retry; a model that fits retries as before."""
        torch = self._dgpu_then_apu(monkeypatch)
        calls: list = []

        def _no_shortfall(model_size_bytes, avail_mib, *_a, **_kw):
            calls.append((model_size_bytes, avail_mib))
            return None

        launches = _run_auto_load(
            monkeypatch,
            tmp_path,
            torch,
            None,
            returncode = 1,
            output = "ROCm error: device kernel image is invalid",
            model_bytes = 1024,
            apu_ram_stub = _no_shortfall,
        )
        assert len(calls) == 1, f"the RAM guard ran {len(calls)} times, expected once"
        _retry = [env for _c, env in launches if env.get("ROCR_VISIBLE_DEVICES") == "1"]
        assert _retry, "the arch-crash retry did not fire"
        assert all("GGML_CUDA_ENABLE_UNIFIED_MEMORY" not in env for env in _retry)

    @staticmethod
    def _override_log(monkeypatch):
        """Collect the pageable-override log line. structlog, so caplog cannot see it."""
        lines: list = []
        monkeypatch.setattr(
            llama_cpp.logger,
            "warning",
            lambda msg, *a, **kw: lines.append(msg % a if a else msg),
        )
        return lines

    def _respawn_unmapped_and_oversized(self, tmp_path, monkeypatch, capture):
        """The respawn lands on the APU, is oversized there, and was asked to load
        without mmap -- the one shape where the override is what lets it finish."""
        torch = self._dgpu_then_apu(monkeypatch)
        return _run_auto_load(
            monkeypatch,
            tmp_path,
            torch,
            None,
            returncode = 1,
            output = "ROCm error: device kernel image is invalid",
            model_bytes = 20 * 1024**3,
            capture = capture,
            apu_ram_stub = lambda *_a, **_kw: (
                "This model needs about 20 GB but only about 8 GB of memory is available."
            ),
            intent_kwargs = {"extra_args": ["--no-mmap"]},
        )

    def test_the_opt_out_silences_the_retrys_apu_advisory_and_keeps_the_mode(
        self, tmp_path, monkeypatch, probe_env
    ):
        """UNSLOTH_ALLOW_HOST_OFFLOAD silences the APU advisory only; the chosen mode stays."""
        monkeypatch.setenv("UNSLOTH_ALLOW_HOST_OFFLOAD", "1")
        capture: dict = {}
        logged = self._override_log(monkeypatch)

        launches = self._respawn_unmapped_and_oversized(tmp_path, monkeypatch, capture)

        _retry = [cmd for cmd, env in launches if env.get("ROCR_VISIBLE_DEVICES") == "1"]
        assert _retry, "the arch-crash retry did not fire"
        assert all("--no-mmap" in cmd for cmd in _retry), _retry
        assert capture["backend"].last_load_warning is None, (
            "the opt-out left the retry's APU advisory in memory_warning: "
            f"{capture['backend'].last_load_warning}"
        )
        assert [line for line in logged if "keeping the unmapped load mode" in line], logged

    def test_without_the_opt_out_the_retrys_advisory_still_names_the_mode(
        self, tmp_path, monkeypatch, probe_env
    ):
        """The control: without the opt-out, the respawn still warns and names the chosen mode."""
        monkeypatch.delenv("UNSLOTH_ALLOW_HOST_OFFLOAD", raising = False)
        capture: dict = {}

        launches = self._respawn_unmapped_and_oversized(tmp_path, monkeypatch, capture)

        _retry = [cmd for cmd, env in launches if env.get("ROCR_VISIBLE_DEVICES") == "1"]
        assert _retry, "the arch-crash retry did not fire"
        assert all("--no-mmap" in cmd for cmd in _retry), _retry
        warning = capture["backend"].last_load_warning or ""
        assert "only about 8 GB" in warning, warning
        assert "kept the load mode you chose" in warning, warning


class TestArchCrashRetryReplacesTheCrashedSelectionsWarning:
    """The retry's RAM warning replaces the crashed selection's, since the first notice would outlive it."""

    def _apu_then_dgpu(self, monkeypatch, *, dgpu_free_mib):
        # APU outranks the dGPU so auto pins it and the APU guard asks; RAM stub keeps it on top.
        _apply_os(monkeypatch, "linux", is_rocm = True)
        monkeypatch.setattr(
            LlamaCppBackend, "_rocm_unified_memory_gpu_ids", staticmethod(lambda: {0})
        )
        monkeypatch.setattr(
            LlamaCppBackend, "_available_system_memory_mib", staticmethod(lambda: 60000)
        )
        return _fake_torch(
            [
                _device("gfx1151", free_mib = 47000, is_integrated = 1),
                _device("gfx1030", free_mib = dgpu_free_mib),
            ],
            vendor = "amd",
        )

    @staticmethod
    def _apu_stub(calls):
        # Counted, not raised: the launch path's except-Exception would swallow an AssertionError.
        def _shortfall(model_size_bytes, avail_mib, *_a, **_kw):
            calls.append((model_size_bytes, avail_mib))
            return "This model needs about 20 GB but only about 8 GB of memory is available."

        return _shortfall

    def test_a_comfortable_retry_clears_the_dead_selections_warning(
        self, tmp_path, monkeypatch, probe_env
    ):
        torch = self._apu_then_dgpu(monkeypatch, dgpu_free_mib = 30000)
        # Auto pins a dGPU that holds the model; drop that tier so the APU-first case runs.
        _select = LlamaCppBackend._select_gpus
        monkeypatch.setattr(
            LlamaCppBackend,
            "_select_gpus",
            staticmethod(lambda *a, integrated = frozenset(), **k: _select(*a, **k)),
        )
        calls: list = []
        capture: dict = {}
        launches = _run_auto_load(
            monkeypatch,
            tmp_path,
            torch,
            None,
            returncode = 1,
            output = "ROCm error: device kernel image is invalid",
            model_bytes = 20 * 1024**3,
            capture = capture,
            apu_ram_stub = self._apu_stub(calls),
        )
        assert calls, "the pre-launch APU RAM guard never ran, so nothing was warned"
        _retry = [env for _c, env in launches if env.get("ROCR_VISIBLE_DEVICES") == "1"]
        assert _retry, "the arch-crash retry did not fire"
        assert capture["backend"].last_load_warning is None, (
            "the response still carries the crashed APU's shortfall for a child that "
            "runs on the discrete card"
        )

    def test_a_shortfall_that_still_stands_survives_the_retry(
        self, tmp_path, monkeypatch, probe_env
    ):
        """Clearing the dead verdict must not silence a live one; a narrower respawn re-warns a real
        spill."""
        torch = self._apu_then_dgpu(monkeypatch, dgpu_free_mib = 4000)
        capture: dict = {}
        launches = _run_auto_load(
            monkeypatch,
            tmp_path,
            torch,
            None,
            returncode = 1,
            output = "ROCm error: device kernel image is invalid",
            model_bytes = 20 * 1024**3,
            capture = capture,
            apu_ram_stub = self._apu_stub([]),
            host_offload_stub = (
                lambda *_a, **_kw: "About 16 GB of this model does not fit in GPU memory."
            ),
        )
        _retry = [env for _c, env in launches if env.get("ROCR_VISIBLE_DEVICES") == "1"]
        assert _retry, "the arch-crash retry did not fire"
        assert "does not fit in GPU memory" in (capture["backend"].last_load_warning or "")


class TestHsaOverrideGfxVersion:
    """HSA_OVERRIDE_GFX_VERSION: the gate follows the presented arch the runtime reports, not raw
    silicon."""

    def test_a_spoofed_arch_is_gated_on_what_the_runtime_reports(
        self, tmp_path, monkeypatch, probe_env
    ):
        _apply_os(monkeypatch, "linux", is_rocm = True)
        monkeypatch.setenv("HSA_OVERRIDE_GFX_VERSION", "10.3.0")
        _binary_with_marker(tmp_path, {"mapped_targets": GFX103X})
        _install_torch(
            monkeypatch,
            [_device("gfx1030", free_mib = 8000), _device("gfx1036", free_mib = 30000)],
            vendor = "amd",
        )
        assert LlamaCppBackend._get_gpu_free_memory(
            binary = str(tmp_path / "build" / "bin" / "llama-server"), for_llama_server = True
        ) == [(0, 8000)]


class TestAnInstallFromBeforeThisPr:
    """An install without mapped_targets must behave exactly as before the fix, never dropping to CPU."""

    OLD_MARKER = {
        "release_tag": "b10107",
        "asset": "app-b10107-windows-x64-rocm-gfx110X.zip",
        "install_kind": "app",
        "bundle_profile": "rocm",
        "runtime_line": "rocm",
        "coverage_class": "gfx110X",
        "install_fingerprint": "unchanged-by-this-pr",
        "installed_at_utc": "2026-07-01T00:00:00Z",
    }

    def test_the_probe_keeps_every_device(self, tmp_path, monkeypatch, probe_env):
        _apply_os(monkeypatch, "linux", is_rocm = True)
        # Stub system RAM: the APU pool is capped by real free RAM, so 11152 is host-dependent.
        monkeypatch.setattr(
            LlamaCppBackend, "_available_system_memory_mib", staticmethod(lambda: 60000)
        )
        (tmp_path / "UNSLOTH_PREBUILT_INFO.json").write_text(
            json.dumps(self.OLD_MARKER), encoding = "utf-8"
        )
        _install_torch(
            monkeypatch,
            [
                _device("gfx1101", free_mib = 12049),
                _device("gfx1036", free_mib = 12176, is_integrated = 1),
            ],
            vendor = "amd",
        )
        assert LlamaCppBackend._get_gpu_free_memory(
            binary = str(tmp_path / "build" / "bin" / "llama-server"), for_llama_server = True
        ) == [(0, 12049), (1, 11152)]

    def test_the_launch_is_not_masked_onto_the_cpu(self, tmp_path, monkeypatch, probe_env):
        """An old GPU install must not be gated to CPU by a marker the gate cannot read."""
        _apply_os(monkeypatch, "linux", is_rocm = True)
        monkeypatch.setattr(
            LlamaCppBackend, "_available_system_memory_mib", staticmethod(lambda: 60000)
        )
        (tmp_path / "UNSLOTH_PREBUILT_INFO.json").write_text(
            json.dumps(self.OLD_MARKER), encoding = "utf-8"
        )
        launches = _run_auto_load(
            monkeypatch,
            tmp_path,
            _fake_torch(
                [
                    _device("gfx1101", free_mib = 12049),
                    _device("gfx1036", free_mib = 30000, is_integrated = 1),
                ],
                vendor = "amd",
            ),
            None,
            returncode = None,
        )
        assert len(launches) == 1
        _cmd, env = launches[0]
        assert env.get("HIP_VISIBLE_DEVICES") != "-1", "an old install was gated onto the CPU"
        # Not gated, and auto now prefers the dGPU that holds the model over the
        # shared-pool iGPU (#7624). CUDA_VISIBLE_DEVICES is 0 because ROCr re-indexes
        # the visible agents from zero; the physical pick is ROCR's.
        assert _visibility(env) == {"ROCR_VISIBLE_DEVICES": "0", "CUDA_VISIBLE_DEVICES": "0"}


class TestArchForcedCpuFlagLifecycle:
    """``_arch_gate_forced_cpu`` drives ``holds_no_vram``, so it has to be
    per-load state: a CPU-masked launch that kept the flag would go on claiming
    zero VRAM for the GPU load that replaces it."""

    def _host(self):
        return [
            _device("gfx1101", free_mib = 12049),
            _device("gfx1036", free_mib = 30000, is_integrated = 1),
        ]

    def test_every_device_uncovered_sets_it(self, tmp_path, monkeypatch, probe_env):
        _apply_os(monkeypatch, "linux", is_rocm = True)
        monkeypatch.setattr(
            LlamaCppBackend, "_available_system_memory_mib", staticmethod(lambda: 60000)
        )
        capture: dict = {}
        _run_auto_load(
            monkeypatch,
            tmp_path,
            _fake_torch(self._host(), vendor = "amd"),
            GFX103X,
            returncode = None,
            capture = capture,
        )
        backend = capture["backend"]
        assert backend._arch_gate_forced_cpu is True
        # The GPU arbiter reads this: a CPU-masked child must not keep the CHAT claim.
        assert backend.holds_no_vram is True

    def test_a_covered_card_leaves_it_alone(self, tmp_path, monkeypatch, probe_env):
        _apply_os(monkeypatch, "linux", is_rocm = True)
        monkeypatch.setattr(
            LlamaCppBackend, "_available_system_memory_mib", staticmethod(lambda: 60000)
        )
        capture: dict = {}
        _run_auto_load(
            monkeypatch,
            tmp_path,
            _fake_torch(self._host(), vendor = "amd"),
            GFX110X,
            returncode = None,
            capture = capture,
        )
        backend = capture["backend"]
        assert backend._arch_gate_forced_cpu is False
        assert backend.holds_no_vram is False

    def test_unload_clears_it(self):
        backend = LlamaCppBackend()
        backend._arch_gate_forced_cpu = True
        backend.unload_model()
        assert backend._arch_gate_forced_cpu is False


class TestTheForcedCpuFlagIsNotSticky:
    """The forced-CPU flag must reset per load, or a VRAM-holding server is reported as holding none."""

    def _load(self, monkeypatch, tmp_path, targets, capture):
        _apply_os(monkeypatch, "linux", is_rocm = True)
        monkeypatch.setattr(
            LlamaCppBackend, "_available_system_memory_mib", staticmethod(lambda: 60000)
        )
        return _run_auto_load(
            monkeypatch,
            tmp_path,
            _fake_torch(
                [
                    _device("gfx1101", free_mib = 12049),
                    _device("gfx1036", free_mib = 30000, is_integrated = 1),
                ],
                vendor = "amd",
            ),
            targets,
            returncode = None,
            capture = capture,
        )

    def test_a_covered_load_after_a_gated_one_clears_it(self, tmp_path, monkeypatch, probe_env):
        """Same instance reloads on a build that covers the dGPU with no unload; the gated flag must
        clear."""
        gated: dict = {}
        self._load(monkeypatch, tmp_path, GFX103X, gated)
        assert gated["backend"]._arch_gate_forced_cpu is True

        covered: dict = {}
        second = tmp_path / "second"
        second.mkdir()
        self._load(monkeypatch, second, GFX110X, covered)
        # The harness builds a fresh backend per drive; without this the assert passes on a default.
        backend = covered["backend"]
        assert backend._arch_gate_forced_cpu is False
        assert backend.holds_no_vram is False

    def test_the_publish_overwrites_a_stale_true(self, tmp_path, monkeypatch, probe_env):
        """A covered launch must publish False over a stale True left on the same instance."""
        _apply_os(monkeypatch, "linux", is_rocm = True)
        monkeypatch.setattr(
            LlamaCppBackend, "_available_system_memory_mib", staticmethod(lambda: 60000)
        )
        _real_init = LlamaCppBackend.__init__

        def _init_with_stale_flag(self, *args, **kwargs):
            _real_init(self, *args, **kwargs)
            self._arch_gate_forced_cpu = True

        monkeypatch.setattr(LlamaCppBackend, "__init__", _init_with_stale_flag)
        covered: dict = {}
        self._load(monkeypatch, tmp_path, GFX110X, covered)
        assert covered["backend"]._arch_gate_forced_cpu is False
        assert covered["backend"].holds_no_vram is False

    def test_the_diffusion_state_path_clears_it(self):
        """A diffusion runner holds VRAM, so its state block must reset the gate flag."""
        source = (
            Path(__file__).resolve().parent.parent / "core" / "inference" / "llama_cpp.py"
        ).read_text(encoding = "utf-8")
        block = source.split("Diffusion is never tensor-parallel")[1].split("def ")[0]
        assert "self._arch_gate_forced_cpu = False" in block

    def test_the_flag_is_published_not_only_set(self):
        """A branch that only assigns True can never clear a previous launch's value."""
        source = (
            Path(__file__).resolve().parent.parent / "core" / "inference" / "llama_cpp.py"
        ).read_text(encoding = "utf-8")
        assert "self._arch_gate_forced_cpu = bool(_arch_gate_forced_cpu)" in source
        assert "self._arch_gate_forced_cpu = True" not in source


class TestInheritedSplitEnvGoesWithTheArgvStrip:
    """Stripping argv split flags alone leaves inherited LLAMA_ARG_SPLIT_MODE env in force."""

    def _host(self):
        return [
            _device("gfx1101", free_mib = 12049),
            _device("gfx1036", free_mib = 30000, is_integrated = 1),
        ]

    def test_the_forced_cpu_launch_clears_both(self, tmp_path, monkeypatch, probe_env):
        _apply_os(monkeypatch, "linux", is_rocm = True)
        monkeypatch.setattr(
            LlamaCppBackend, "_available_system_memory_mib", staticmethod(lambda: 60000)
        )
        launches = _run_auto_load(
            monkeypatch,
            tmp_path,
            _fake_torch(self._host(), vendor = "amd"),
            GFX103X,
            returncode = None,
            # Split mode unset on purpose: tensor->layer reconciliation only clears a present mode.
            env_extra = {"LLAMA_ARG_TENSOR_SPLIT": "3,1"},
        )
        assert len(launches) == 1
        cmd, env = launches[0]
        assert "LLAMA_ARG_TENSOR_SPLIT" not in env
        assert "--split-mode" not in cmd and "--tensor-split" not in cmd
        assert env.get("HIP_VISIBLE_DEVICES") == "-1"

    def test_an_inherited_tensor_mode_cannot_survive_the_forced_cpu_strip(
        self, tmp_path, monkeypatch, probe_env
    ):
        """The abort this strip prevents: llama.cpp fails the load with
        "LLAMA_SPLIT_MODE_TENSOR needs >= 1 devices" once the mask hides every device,
        and an inherited tensor mode reinstates it after the argv flag is gone."""
        _apply_os(monkeypatch, "linux", is_rocm = True)
        monkeypatch.setattr(
            LlamaCppBackend, "_available_system_memory_mib", staticmethod(lambda: 60000)
        )
        launches = _run_auto_load(
            monkeypatch,
            tmp_path,
            _fake_torch(self._host(), vendor = "amd"),
            GFX103X,
            returncode = None,
            intent_kwargs = {"tensor_parallel": True},
            env_extra = {"LLAMA_ARG_SPLIT_MODE": "tensor"},
        )
        assert launches
        cmd, env = launches[0]
        assert "LLAMA_ARG_SPLIT_MODE" not in env
        assert "--split-mode" not in cmd

    def test_the_narrowed_pin_clears_both(self, tmp_path, monkeypatch, probe_env):
        """Survivor pins re-index devices, so an inherited positional ratio hits a wrong card."""
        _apply_os(monkeypatch, "linux", is_rocm = True)
        monkeypatch.setattr(
            LlamaCppBackend, "_available_system_memory_mib", staticmethod(lambda: 60000)
        )
        monkeypatch.setattr(
            LlamaCppBackend, "_arch_gate_survivors", staticmethod(lambda _b = None: [0])
        )
        launches = _run_auto_load(
            monkeypatch,
            tmp_path,
            _fake_torch(self._host(), vendor = "amd"),
            GFX110X,
            returncode = None,
            model_bytes = 400 * 1024**3,
            env_extra = {"LLAMA_ARG_TENSOR_SPLIT": "3,1"},
        )
        assert launches
        _cmd, env = launches[0]
        assert "LLAMA_ARG_TENSOR_SPLIT" not in env

    def test_an_ordinary_load_keeps_them(self, tmp_path, monkeypatch, probe_env):
        """Only the gate's branches clear these; an ordinary launch keeps inherited settings."""
        _apply_os(monkeypatch, "linux", is_rocm = True)
        monkeypatch.setattr(
            LlamaCppBackend, "_available_system_memory_mib", staticmethod(lambda: 60000)
        )
        launches = _run_auto_load(
            monkeypatch,
            tmp_path,
            _fake_torch([_device("gfx1101", free_mib = 20000)], vendor = "amd"),
            GFX110X,
            returncode = None,
            env_extra = {"LLAMA_ARG_TENSOR_SPLIT": "3,1"},
        )
        assert launches
        _cmd, env = launches[0]
        assert env.get("LLAMA_ARG_TENSOR_SPLIT") == "3,1"


# A build whose --help probe answered (old spellings only): an unanswered probe gets no lock (#15828).
_PROBED_CAPS = {"help_probe_ok": True, "flags": ["--mlock", "--no-mmap"]}


class TestTheForcedCpuLaunchAppliesThePageLock:
    """Residency must be judged on the post-gate devices, or a forced-CPU load skips the page-lock."""

    def _run(self, tmp_path, monkeypatch, *, targets):
        _apply_os(monkeypatch, "linux", is_rocm = True)
        monkeypatch.setattr(
            LlamaCppBackend, "_available_system_memory_mib", staticmethod(lambda: 200000)
        )
        import utils.model_memory_settings as _mem_settings

        monkeypatch.setattr(_mem_settings, "get_model_memory_settings", lambda: (True, False))
        capture: dict = {}
        backend = LlamaCppBackend()
        # Known block count lets _offloads_every_layer answer True for the manual maximum.
        backend._n_layers = 32
        launches = _run_auto_load(
            monkeypatch,
            tmp_path,
            _fake_torch(
                [
                    _device("gfx1030", free_mib = 40000),
                    _device("gfx1031", free_mib = 30000),
                ],
                vendor = "amd",
            ),
            targets,
            returncode = None,
            capture = capture,
            backend = backend,
            intent_kwargs = {"gpu_memory_mode": "manual", "gpu_layers": 33},
            server_caps = _PROBED_CAPS,
        )
        return launches, capture

    def test_the_masked_child_gets_the_lock(self, tmp_path, monkeypatch, probe_env):
        launches, capture = self._run(tmp_path, monkeypatch, targets = ["gfx908"])
        assert launches
        cmd, env = launches[0]
        assert env.get("HIP_VISIBLE_DEVICES") == "-1", _visibility(env)
        assert "--mlock" in cmd or "mmap+mlock" in " ".join(cmd), cmd
        assert capture["backend"]._memory_mlock_applicable is True

    def test_a_covered_host_still_skips_it(self, tmp_path, monkeypatch, probe_env):
        """Covered cards mean a fully offloaded launch, so the existing skip must stand."""
        launches, capture = self._run(tmp_path, monkeypatch, targets = GFX103X)
        assert launches
        cmd, env = launches[0]
        assert env.get("HIP_VISIBLE_DEVICES") != "-1"
        assert "--mlock" not in cmd
        assert capture["backend"]._memory_mlock_applicable is False


class TestForcedCpuNeedsRealArchEvidence:
    """Empty probe results can be a one-shot error, so forced-CPU must re-derive the gate verdict."""

    def _run(self, tmp_path, monkeypatch, *, targets, flaky):
        _apply_os(monkeypatch, "linux", is_rocm = True)
        real = LlamaCppBackend._get_gpu_memory
        calls = {"n": 0}

        def _probe(binary = None, *, for_llama_server = False):
            calls["n"] += 1
            if flaky and calls["n"] == 1:
                return []
            return real(binary, for_llama_server = for_llama_server)

        monkeypatch.setattr(LlamaCppBackend, "_get_gpu_memory", staticmethod(_probe))
        capture: dict = {}
        _run_auto_load(
            monkeypatch,
            tmp_path,
            _fake_torch([_device("gfx1030", free_mib = 12049)], vendor = "amd"),
            targets,
            returncode = None,
            capture = capture,
        )
        return capture["backend"]

    def test_a_transient_probe_failure_does_not_force_cpu(self, tmp_path, monkeypatch, probe_env):
        """Nothing was filtered, so an empty gated result is the probe, not the gate."""
        backend = self._run(tmp_path, monkeypatch, targets = GFX103X, flaky = True)
        assert backend._arch_gate_forced_cpu is False

    def test_an_unmarked_install_does_not_force_cpu(self, tmp_path, monkeypatch, probe_env):
        """No marker means unknown coverage; the fail-open filter cannot empty anything."""
        backend = self._run(tmp_path, monkeypatch, targets = None, flaky = True)
        assert backend._arch_gate_forced_cpu is False

    def test_a_genuinely_uncovered_host_still_forces_cpu(self, tmp_path, monkeypatch, probe_env):
        backend = self._run(tmp_path, monkeypatch, targets = ["gfx908"], flaky = False)
        assert backend._arch_gate_forced_cpu is True


class TestTheApuRetryRecomputesThePageLock:
    """The page-lock must be recomputed on the retry, since the devices, and so residency, changed."""

    def _dgpu_then_apu(self, monkeypatch):
        monkeypatch.setattr(
            LlamaCppBackend, "_rocm_unified_memory_gpu_ids", staticmethod(lambda: {1})
        )
        return _fake_torch(
            [
                _device("gfx1201", free_mib = 40000),
                _device("gfx1151", free_mib = 30000, is_integrated = 1),
            ],
            vendor = "amd",
        )

    def _run(self, tmp_path, monkeypatch, *, mlock):
        _apply_os(monkeypatch, "linux", is_rocm = True)
        monkeypatch.setattr(
            LlamaCppBackend, "_available_system_memory_mib", staticmethod(lambda: 200000)
        )
        import utils.model_memory_settings as _mem_settings

        # (keep_resident, no_ram_reserve) snapshot: should_mlock and apply_model_memory_policy both read it.
        monkeypatch.setattr(_mem_settings, "get_model_memory_settings", lambda: (mlock, False))

        capture: dict = {}
        launches = _run_auto_load(
            monkeypatch,
            tmp_path,
            self._dgpu_then_apu(monkeypatch),
            None,
            returncode = 1,
            output = "ROCm error: device kernel image is invalid",
            capture = capture,
            server_caps = _PROBED_CAPS,
        )
        return launches, capture

    def test_the_respawn_onto_the_apu_gets_the_lock(self, tmp_path, monkeypatch, probe_env):
        launches, capture = self._run(tmp_path, monkeypatch, mlock = True)
        retry = [(cmd, env) for cmd, env in launches if env.get("ROCR_VISIBLE_DEVICES") == "1"]
        assert (
            retry
        ), f"the arch-crash retry never targeted the APU: {[_visibility(e) for _c, e in launches]}"
        cmd, _env = retry[0]
        assert "--mlock" in cmd or "mmap+mlock" in " ".join(cmd), cmd
        assert capture["backend"]._memory_mlock_applicable is True

    def test_page_locking_off_changes_nothing(self, tmp_path, monkeypatch, probe_env):
        launches, _capture = self._run(tmp_path, monkeypatch, mlock = False)
        assert launches
        for cmd, _env in launches:
            assert "--mlock" not in cmd

    def test_the_users_own_extra_args_survive_the_recompute(self, tmp_path, monkeypatch, probe_env):
        """The recompute only adds the lock; removing it by scan would drop the user's next argv entry."""
        _apply_os(monkeypatch, "linux", is_rocm = True)
        monkeypatch.setattr(
            LlamaCppBackend, "_available_system_memory_mib", staticmethod(lambda: 200000)
        )
        import utils.model_memory_settings as _mem_settings

        monkeypatch.setattr(_mem_settings, "get_model_memory_settings", lambda: (True, False))
        capture: dict = {}
        launches = _run_auto_load(
            monkeypatch,
            tmp_path,
            self._dgpu_then_apu(monkeypatch),
            None,
            returncode = 1,
            output = "ROCm error: device kernel image is invalid",
            capture = capture,
            # -c 8192 is the entry a valueless-flag scan would eat with --no-mmap.
            intent_kwargs = {"extra_args": ["--no-mmap", "-c", "8192"]},
            server_caps = _PROBED_CAPS,
        )
        retry = [(cmd, env) for cmd, env in launches if env.get("ROCR_VISIBLE_DEVICES") == "1"]
        assert retry, [_visibility(e) for _c, e in launches]
        cmd, _env = retry[0]
        assert "--no-mmap" in cmd, f"a user memory flag was stripped by the recompute: {cmd}"
        assert cmd[cmd.index("-c") + 1] == "8192", f"the extra after --no-mmap was eaten: {cmd}"
        assert "--mlock" in cmd, cmd
        assert capture["backend"]._memory_mlock_applicable is True
        assert capture["backend"]._memory_state[0] is True


class TestTheCarveOutDecidesTheUnifiedMemoryEnv:
    """Launch behavior for the ROCm APU carve-out gate."""

    def _apu(self, monkeypatch, carve_out_bytes, ram_mib):
        _apply_os(monkeypatch, "linux", is_rocm = True)
        monkeypatch.setattr(
            LlamaCppBackend, "_rocm_unified_memory_gpu_ids", staticmethod(lambda: {0})
        )
        monkeypatch.setattr(
            LlamaCppBackend, "_available_system_memory_mib", staticmethod(lambda: ram_mib)
        )
        return _fake_torch(
            [
                _device(
                    "gfx1151",
                    free_mib = 47000,
                    total_bytes = carve_out_bytes,
                    is_integrated = 1,
                )
            ],
            vendor = "amd",
        )

    def _load(
        self,
        tmp_path,
        monkeypatch,
        torch,
        env_extra = None,
        model_bytes = 40 * GIB,
    ):
        backend = LlamaCppBackend()
        backend._n_layers = 8
        return _run_auto_load(
            monkeypatch,
            tmp_path,
            torch,
            None,
            returncode = None,
            env_extra = env_extra,
            model_bytes = model_bytes,
            backend = backend,
            intent_kwargs = {"gpu_memory_mode": "manual", "gpu_layers": 9},
        )

    def test_a_small_carve_out_gets_it(self, tmp_path, monkeypatch, probe_env):
        torch = self._apu(monkeypatch, 16 * GIB, 117_000)
        _cmd, env = self._load(tmp_path, monkeypatch, torch)[0]
        assert env.get("GGML_CUDA_ENABLE_UNIFIED_MEMORY") == "1"

    def test_linux_does_not_get_it_by_default(self, tmp_path, monkeypatch, probe_env):
        torch = self._apu(monkeypatch, 16 * GIB, 117_000)
        monkeypatch.setattr(
            LlamaCppBackend,
            "_linux_declines_default_managed_memory",
            staticmethod(lambda: sys.platform.startswith("linux")),
        )
        _cmd, env = self._load(tmp_path, monkeypatch, torch)[0]
        assert "GGML_CUDA_ENABLE_UNIFIED_MEMORY" not in env

    def test_linux_still_gets_it_with_the_opt_in(self, tmp_path, monkeypatch, probe_env):
        torch = self._apu(monkeypatch, 16 * GIB, 117_000)
        monkeypatch.setattr(
            LlamaCppBackend,
            "_linux_declines_default_managed_memory",
            staticmethod(lambda: sys.platform.startswith("linux")),
        )
        _cmd, env = self._load(
            tmp_path, monkeypatch, torch, {"UNSLOTH_ENABLE_UNIFIED_MEMORY": "1"}
        )[0]
        assert env.get("GGML_CUDA_ENABLE_UNIFIED_MEMORY") == "1"

    def test_a_carve_out_bigger_than_host_ram_does_not(self, tmp_path, monkeypatch, probe_env):
        torch = self._apu(monkeypatch, 64 * GIB, 58_880)
        _cmd, env = self._load(tmp_path, monkeypatch, torch)[0]
        assert "GGML_CUDA_ENABLE_UNIFIED_MEMORY" not in env

    def test_the_user_can_still_ask_for_it_on_that_host(self, tmp_path, monkeypatch, probe_env):
        torch = self._apu(monkeypatch, 64 * GIB, 58_880)
        _cmd, env = self._load(
            tmp_path, monkeypatch, torch, {"GGML_CUDA_ENABLE_UNIFIED_MEMORY": "1"}
        )[0]
        assert env.get("GGML_CUDA_ENABLE_UNIFIED_MEMORY") == "1"

    def test_the_opt_out_still_wins_on_a_host_that_would_get_it(
        self, tmp_path, monkeypatch, probe_env
    ):
        torch = self._apu(monkeypatch, 16 * GIB, 117_000)
        _cmd, env = self._load(
            tmp_path, monkeypatch, torch, {"UNSLOTH_DISABLE_UNIFIED_MEMORY": "1"}
        )[0]
        assert "GGML_CUDA_ENABLE_UNIFIED_MEMORY" not in env

    def _apu_and_dgpu(self, monkeypatch, ram_mib):
        _apply_os(monkeypatch, "linux", is_rocm = True)
        monkeypatch.setattr(
            LlamaCppBackend, "_rocm_unified_memory_gpu_ids", staticmethod(lambda: {0})
        )
        monkeypatch.setattr(
            LlamaCppBackend, "_available_system_memory_mib", staticmethod(lambda: ram_mib)
        )
        return _fake_torch(
            [
                _device("gfx1151", free_mib = 7000, total_bytes = 8 * GIB, is_integrated = 1),
                _device("gfx1100", free_mib = 60000, total_bytes = 64 * GIB),
            ],
            vendor = "amd",
        )

    def test_the_enable_switch_cannot_reach_a_mixed_selection(
        self, tmp_path, monkeypatch, probe_env
    ):
        torch = self._apu_and_dgpu(monkeypatch, 40_000)
        _cmd, env = _run_auto_load(
            monkeypatch,
            tmp_path,
            torch,
            None,
            returncode = None,
            intent_kwargs = {
                "gpu_ids": (0, 1),
                "gpu_memory_mode": "manual",
                "gpu_layers": 1,
            },
            env_extra = {"UNSLOTH_ENABLE_UNIFIED_MEMORY": "1"},
        )[0]
        assert _visibility(env) == {"ROCR_VISIBLE_DEVICES": "0,1", "CUDA_VISIBLE_DEVICES": "0,1"}
        assert "GGML_CUDA_ENABLE_UNIFIED_MEMORY" not in env

    def test_a_discrete_card_in_the_launch_keeps_it_off(self, tmp_path, monkeypatch, probe_env):
        torch = self._apu_and_dgpu(monkeypatch, 40_000)
        _cmd, env = _run_auto_load(
            monkeypatch,
            tmp_path,
            torch,
            None,
            returncode = None,
            intent_kwargs = {
                "gpu_ids": (0, 1),
                "gpu_memory_mode": "manual",
                "gpu_layers": 1,
            },
        )[0]
        assert _visibility(env) == {"ROCR_VISIBLE_DEVICES": "0,1", "CUDA_VISIBLE_DEVICES": "0,1"}
        assert "GGML_CUDA_ENABLE_UNIFIED_MEMORY" not in env

    def test_the_arch_gate_narrowing_onto_the_apu_adds_it_back(
        self, tmp_path, monkeypatch, probe_env
    ):
        torch = self._apu_and_dgpu(monkeypatch, 40_000)
        launches = _run_auto_load(
            monkeypatch,
            tmp_path,
            torch,
            ["gfx1151"],
            returncode = None,
            model_bytes = 400 * GIB,
            env_extra = {"UNSLOTH_ENABLE_UNIFIED_MEMORY": "1"},
        )
        _cmd, env = launches[0]
        assert _visibility(env) == {"ROCR_VISIBLE_DEVICES": "0", "CUDA_VISIBLE_DEVICES": "0"}
        assert env.get("GGML_CUDA_ENABLE_UNIFIED_MEMORY") == "1"

    def test_the_narrowed_selection_is_what_a_later_retry_reprices(
        self, tmp_path, monkeypatch, probe_env
    ):
        torch = self._apu_and_dgpu(monkeypatch, 40_000)
        backend = LlamaCppBackend()
        backend._nextn_predict_layers = 1
        backend._tensor_spill_layout = lambda _path, **_kw: _priced_layout()
        launches = _run_auto_load(
            monkeypatch,
            tmp_path,
            torch,
            ["gfx1151"],
            returncode = 1,
            output = "failed to create llama_context",
            model_bytes = 400 * GIB,
            env_extra = {"UNSLOTH_ENABLE_UNIFIED_MEMORY": "1"},
            intent_kwargs = {"extra_args": ["--spec-type", "draft-mtp"]},
            backend = backend,
        )
        first_cmd, first_env = launches[0]
        assert "draft-mtp" in first_cmd and first_env.get("GGML_CUDA_ENABLE_UNIFIED_MEMORY") == "1"
        retries = [(c, e) for c, e in launches if "--spec-default" in c and "draft-mtp" not in c]
        assert retries, [c for c, _e in launches]
        assert all(e.get("GGML_CUDA_ENABLE_UNIFIED_MEMORY") == "1" for _c, e in retries)

    def test_the_opt_out_survives_that_narrowing(self, tmp_path, monkeypatch, probe_env):
        torch = self._apu_and_dgpu(monkeypatch, 40_000)
        launches = _run_auto_load(
            monkeypatch,
            tmp_path,
            torch,
            ["gfx1151"],
            returncode = None,
            model_bytes = 400 * GIB,
            env_extra = {"UNSLOTH_DISABLE_UNIFIED_MEMORY": "1"},
        )
        assert all("GGML_CUDA_ENABLE_UNIFIED_MEMORY" not in env for _c, env in launches)


class TestArchGateTensorDropsUnderStrictMode:
    """UNSLOTH_TENSOR_SPLIT_FALLBACK=0 refuses an arch-gate drop of a requested tensor split (#24260)."""

    def _one_survivor(self, monkeypatch, tmp_path, capture):
        return TestGatedNarrowingDropsDeadTensorMode()._narrowed_tensor_load(
            monkeypatch,
            tmp_path,
            GFX103X,
            devices = [
                _device("gfx1030", free_mib = 12049),
                _device("gfx1036", free_mib = 12176),
            ],
            capture = capture,
        )

    def test_one_survivor_is_reported(self, tmp_path, monkeypatch, probe_env):
        monkeypatch.delenv("UNSLOTH_TENSOR_SPLIT_FALLBACK", raising = False)
        capture: dict = {}
        assert len(self._one_survivor(monkeypatch, tmp_path, capture)) == 1
        assert "kernels for only one of the GPUs" in capture["backend"].last_load_warning

    def test_one_survivor_fails_before_launch(self, tmp_path, monkeypatch, probe_env):
        monkeypatch.setenv("UNSLOTH_TENSOR_SPLIT_FALLBACK", "0")
        capture: dict = {}
        assert self._one_survivor(monkeypatch, tmp_path, capture) == []
        assert isinstance(capture.get("error"), TensorSplitRefused)

    def test_a_single_gpu_crash_retry_is_refused(self, tmp_path, monkeypatch, probe_env):
        monkeypatch.setenv("UNSLOTH_TENSOR_SPLIT_FALLBACK", "0")
        _apply_os(monkeypatch, "linux", is_rocm = True)
        monkeypatch.setattr(
            LlamaCppBackend, "_rocm_unified_memory_gpu_ids", staticmethod(lambda: {0})
        )
        monkeypatch.setattr(
            LlamaCppBackend, "_available_system_memory_mib", staticmethod(lambda: 60000)
        )
        torch = _fake_torch(
            [
                _device("gfx1151", free_mib = 40000, is_integrated = 1),
                _device("gfx1030", free_mib = 30000),
            ],
            vendor = "amd",
        )
        capture: dict = {}
        launches = _run_auto_load(
            monkeypatch,
            tmp_path,
            torch,
            None,
            returncode = 1,
            output = "ROCm error: device kernel image is invalid",
            capture = capture,
            intent_kwargs = {"tensor_parallel": True},
        )
        assert not [cmd for cmd, env in launches if env.get("ROCR_VISIBLE_DEVICES") == "1"]
        assert isinstance(capture.get("error"), TensorSplitRefused)

    def test_a_forced_cpu_launch_is_refused(self, tmp_path, monkeypatch, probe_env):
        monkeypatch.setenv("UNSLOTH_TENSOR_SPLIT_FALLBACK", "0")
        _apply_os(monkeypatch, "linux", is_rocm = True)
        monkeypatch.setattr(
            LlamaCppBackend, "_available_system_memory_mib", staticmethod(lambda: 60000)
        )
        capture: dict = {}
        launches = _run_auto_load(
            monkeypatch,
            tmp_path,
            _fake_torch(TestInheritedSplitEnvGoesWithTheArgvStrip()._host(), vendor = "amd"),
            GFX103X,
            returncode = None,
            capture = capture,
            intent_kwargs = {"gpu_memory_mode": "manual", "gpu_layers": 20, "tensor_parallel": True},
        )
        assert launches == []
        assert "kernels for none of the GPUs" in str(capture.get("error"))
