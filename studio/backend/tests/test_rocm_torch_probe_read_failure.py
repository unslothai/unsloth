# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""ROCm torch counts the cards but its memory read raises (a HIP context gone bad in a long-lived
backend): the probe sizes them from llama-server --list-devices instead of returning nothing,
which would let Auto size the context to host RAM (1M -> 8K on 2x R9700)."""

import sys
import types

import pytest

import core.inference.llama_cpp as llama_cpp
import core.training.worker as worker  # imported before torch is faked
from core.inference.llama_cpp import LlamaCppBackend

BINARY = r"C:\llama\llama-server.exe"
R9700 = "AMD Radeon AI PRO R9700 (32624 MiB, 32472 MiB free)"
IGPU = "AMD Radeon(TM) Graphics (2048 MiB, 1900 MiB free)"
MASK_ENV = (
    "CUDA_VISIBLE_DEVICES",
    "HIP_VISIBLE_DEVICES",
    "ROCR_VISIBLE_DEVICES",
    "GPU_DEVICE_ORDINAL",
)


@pytest.fixture
def gr33n(monkeypatch):
    """Windows, ROCm torch over 2x R9700 + the gfx1036 iGPU, amd-smi off, no NVIDIA."""
    from utils.hardware import gpu_query, mig
    import utils.hardware as hardware

    state = {
        "count": 3,
        "read": lambda ordinal: (32473 << 20, 32624 << 20),
        "listed": [("ROCm0", R9700), ("ROCm1", R9700), ("ROCm2", IGPU)],
        "list_calls": 0,
        "reserved": {},
        "kernel": {},
    }
    torch = types.SimpleNamespace(
        __version__ = "2.11.0+rocm7.14",
        version = types.SimpleNamespace(hip = "7.14"),
        cuda = types.SimpleNamespace(
            is_available = lambda: True,
            mem_get_info = object(),
            device_count = lambda: state["count"],
            memory_reserved = lambda ordinal = 0: state["reserved"].get(ordinal, 0),
        ),
    )
    monkeypatch.setitem(sys.modules, "torch", torch)
    for name in MASK_ENV:
        monkeypatch.delenv(name, raising = False)
    monkeypatch.delenv("UNSLOTH_LLAMA_HIP_LIST_DEVICES", raising = False)
    monkeypatch.setattr(llama_cpp, "_hip_inventory_cache", {}, raising = False)
    monkeypatch.setattr(mig, "visible_devices", lambda **_k: None)

    def _no_nvidia_smi(*_a, **_k):
        raise FileNotFoundError("nvidia-smi")

    monkeypatch.setattr(gpu_query, "run_nvidia_smi", _no_nvidia_smi)
    B = LlamaCppBackend
    monkeypatch.setattr(B, "_get_gpu_memory_nvml", staticmethod(lambda: []))
    monkeypatch.setattr(B, "_get_gpu_memory_amd_smi", staticmethod(lambda *a, **k: []))
    monkeypatch.setattr(B, "_is_vulkan_backend", staticmethod(lambda b = None: False))
    monkeypatch.setattr(B, "_is_sycl_only_backend", staticmethod(lambda b = None: False))
    monkeypatch.setattr(
        B, "_installed_ggml_backends", staticmethod(lambda b = None: frozenset({"cpu", "hip"}))
    )
    monkeypatch.setattr(B, "_find_llama_server_binary", staticmethod(lambda: BINARY))
    monkeypatch.setattr(B, "_rocm_unified_memory_gpu_ids", staticmethod(lambda: set()))
    monkeypatch.setattr(B, "_integrated_cuda_gpu_ids", staticmethod(lambda: set()))
    # The prebuilt covers gfx1201 only: the gfx1036 iGPU (physical id 2) is gated out.
    monkeypatch.setattr(B, "_installed_llama_gfx_archs", staticmethod(lambda b = None: {"gfx1201"}))
    monkeypatch.setattr(
        B,
        "_rocm_arch_by_physical_id",
        staticmethod(lambda: {0: "gfx1201", 1: "gfx1201", 2: "gfx1036"}),
    )
    monkeypatch.setattr(hardware, "trusted_mem_get_info", lambda ordinal = 0: state["read"](ordinal))

    def _rows(binary, env = None):
        state["list_calls"] += 1
        return None if state["listed"] is None else list(state["listed"])

    monkeypatch.setattr(B, "_run_list_device_rows", staticmethod(_rows))
    monkeypatch.setattr(hardware, "rocm_windows_free_is_untrusted", lambda: True)
    import utils.hardware.hardware as hw

    monkeypatch.setattr(
        hw, "rocm_linux_kernel_free_mib", lambda d = None, **_k: state["kernel"].get(d)
    )
    token = llama_cpp._TORCH_GPU_READ_FAILED.set(False)
    yield state
    llama_cpp._TORCH_GPU_READ_FAILED.reset(token)


def _hip_error(ordinal):
    raise RuntimeError("HIP error: invalid argument")


def test_a_healthy_torch_read_never_spawns_list_devices(gr33n):
    rows = LlamaCppBackend._get_gpu_memory(BINARY, for_llama_server = True)
    assert rows == [(0, 32473, 32624), (1, 32473, 32624)]
    assert gr33n["list_calls"] == 0


def test_a_failed_torch_read_sizes_the_cards_from_list_devices(gr33n, capsys):
    gr33n["read"] = _hip_error
    rows = LlamaCppBackend._get_gpu_memory(BINARY, for_llama_server = True)
    # Both R9700s, the gfx1036 iGPU still gated out, and the failure logged above debug.
    assert rows == [(0, 32472, 32624), (1, 32472, 32624)]
    assert gr33n["list_calls"] == 1
    assert "torch could not read GPU 0's memory: RuntimeError" in capsys.readouterr().out


def test_one_failed_read_is_filled_from_list_devices(gr33n):
    gr33n["read"] = lambda o: _hip_error(o) if o == 1 else (30000 << 20, 32624 << 20)
    rows = LlamaCppBackend._get_gpu_memory(BINARY, for_llama_server = True)
    # Card 0 keeps torch's own reading; only card 1 comes from the listing.
    assert rows == [(0, 30000, 32624), (1, 32472, 32624)]


def test_a_readable_apu_row_survives_the_fallback(gr33n, monkeypatch):
    # Strix Halo + eGPU: the APU reads fine, the discrete card does not; the listing drops APUs.
    monkeypatch.setattr(LlamaCppBackend, "_rocm_unified_memory_gpu_ids", staticmethod(lambda: {0}))
    monkeypatch.setattr(
        LlamaCppBackend, "_available_system_memory_mib", staticmethod(lambda: 10**6)
    )
    monkeypatch.setattr(
        LlamaCppBackend,
        "_rocm_arch_by_physical_id",
        staticmethod(lambda: {0: "gfx1201", 1: "gfx1201"}),
    )
    gr33n["count"] = 2
    gr33n["read"] = lambda o: _hip_error(o) if o == 1 else (90000 << 20, 98304 << 20)
    gr33n["listed"] = [
        ("ROCm0", "AMD Radeon(TM) 8060S Graphics (98304 MiB, 90000 MiB free)"),
        ("ROCm1", R9700),
    ]
    rows = LlamaCppBackend._get_gpu_memory(BINARY, for_llama_server = True)
    assert [r[0] for r in rows] == [0, 1]
    assert rows[0][2] == 0  # the APU's shared-pool row from torch, total unpublished
    assert rows[1] == (1, 32472, 32624)


def test_without_list_devices_the_cards_torch_did_read_still_count(gr33n):
    gr33n["read"] = lambda o: _hip_error(o) if o == 1 else (30000 << 20, 32624 << 20)
    gr33n["listed"] = None
    assert LlamaCppBackend._get_gpu_memory(BINARY, for_llama_server = True) == [(0, 30000, 32624)]


def test_list_devices_ordinals_map_through_the_mask(gr33n, monkeypatch):
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "1")
    gr33n["count"] = 1
    gr33n["read"] = _hip_error
    gr33n["listed"] = [("ROCm0", R9700)]
    assert LlamaCppBackend._get_gpu_memory(BINARY, for_llama_server = True) == [(1, 32472, 32624)]


def test_the_fallback_honours_the_list_devices_opt_out(gr33n, monkeypatch):
    monkeypatch.setenv("UNSLOTH_LLAMA_HIP_LIST_DEVICES", "0")
    gr33n["read"] = _hip_error
    assert LlamaCppBackend._get_gpu_memory(BINARY, for_llama_server = True) == []
    assert gr33n["list_calls"] == 0


def test_the_no_torch_inventory_still_declines_on_a_rocm_torch_host(gr33n):
    # #22093's chat-only arm stays off when ROCm torch is installed; only a failed read opens it.
    assert LlamaCppBackend.hip_device_inventory(BINARY) == []
    assert gr33n["list_calls"] == 0


def test_no_torch_is_not_a_failed_read(gr33n, monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "torch", None)  # `import torch` raises ImportError
    assert LlamaCppBackend._get_gpu_memory_torch(BINARY, True) == []
    assert llama_cpp._TORCH_GPU_READ_FAILED.get() is False
    assert "torch GPU probe failed" not in capsys.readouterr().out


def test_listed_free_is_capped_by_what_this_process_reserved(gr33n):
    # WDDM: the child's free reading cannot see the parent's allocator, so cap at total - reserved.
    gr33n["read"] = _hip_error
    gr33n["reserved"] = {1: 20000 << 20}
    assert LlamaCppBackend._get_gpu_memory(BINARY, for_llama_server = True) == [
        (0, 32472, 32624),
        (1, 12624, 32624),
    ]


def test_gpu_device_ordinal_declines_the_fallback(gr33n, monkeypatch):
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "0,1")
    monkeypatch.setenv("GPU_DEVICE_ORDINAL", "1")
    gr33n["read"] = _hip_error
    assert LlamaCppBackend._get_gpu_memory(BINARY, for_llama_server = True) == []
    assert gr33n["list_calls"] == 0


def test_listed_free_is_capped_by_the_linux_drm_reading(gr33n):
    # Linux: sysfs counts the desktop and Vulkan users that HIP's free misses.
    gr33n["read"] = _hip_error
    gr33n["kernel"] = {0: 28000}
    assert LlamaCppBackend._get_gpu_memory(BINARY, for_llama_server = True) == [
        (0, 28000, 32624),
        (1, 32472, 32624),
    ]


# Follow-ups: gfx1010 gate, one spawn per load, blind cap off for counted discrete cards.
RX5700 = "AMD Radeon RX 5700 XT (8176 MiB, 8000 MiB free)"


def test_a_listed_gfx1010_card_is_gated_out(gr33n, monkeypatch):
    monkeypatch.setattr(
        LlamaCppBackend,
        "_rocm_arch_by_physical_id",
        staticmethod(lambda: {0: "gfx1201", 1: "gfx1201", 2: "gfx1010"}),
    )
    gr33n["read"] = _hip_error
    gr33n["listed"] = [("ROCm0", R9700), ("ROCm1", R9700), ("ROCm2", RX5700)]
    rows = LlamaCppBackend._get_gpu_memory(BINARY, for_llama_server = True)
    assert [r[0] for r in rows] == [0, 1]


def test_the_listing_spawns_once_per_load(gr33n):
    gr33n["read"] = _hip_error
    with llama_cpp._load_probe_memo_scope():
        llama_cpp._arm_load_probe_memo()
        first = LlamaCppBackend._get_gpu_memory(BINARY, for_llama_server = True)
        second = LlamaCppBackend._get_gpu_memory(BINARY, for_llama_server = True)
    assert first == second == [(0, 32472, 32624), (1, 32472, 32624)]
    assert gr33n["list_calls"] == 1
    # Outside a load (settle / poll), each read is live.
    LlamaCppBackend._get_gpu_memory(BINARY, for_llama_server = True)
    assert gr33n["list_calls"] == 2


@pytest.fixture
def counted(monkeypatch, gr33n):
    archs = {"by_ordinal": {0: ("gfx1201", False), 1: ("gfx1201", False), 2: ("gfx1010", False)}}
    gr33n["count"] = 3
    sys.modules["torch"].cuda.get_device_properties = lambda o: types.SimpleNamespace(ordinal = o)
    monkeypatch.setattr(
        worker, "_rocm_classify_unified_memory", lambda p: archs["by_ordinal"][p.ordinal]
    )
    return archs


def test_counted_discrete_cards_are_not_a_blind_plan(counted):
    assert LlamaCppBackend._rocm_counts_unsized_discrete_gpu(BINARY) is True


def test_only_an_unsupported_card_is_still_a_blind_plan(counted, gr33n):
    gr33n["count"] = 1
    counted["by_ordinal"] = {0: ("gfx1010", False)}
    assert LlamaCppBackend._rocm_counts_unsized_discrete_gpu(BINARY) is False


def test_an_apu_keeps_the_blind_cap(counted):
    counted["by_ordinal"][0] = ("gfx1151", True)
    assert LlamaCppBackend._rocm_counts_unsized_discrete_gpu(BINARY) is False


def test_a_legacy_hip_apu_keeps_the_blind_cap(counted):
    # gfx1103 Phoenix on a pre-6.2 runtime: is_integrated unset, the arch-set classifier says discrete.
    counted["by_ordinal"] = {0: ("gfx1103", False), 1: ("gfx1201", False), 2: ("gfx1201", False)}
    assert LlamaCppBackend._rocm_counts_unsized_discrete_gpu(None) is False


def test_an_unreadable_arch_keeps_the_blind_cap(counted, gr33n):
    def _boom(o):
        raise RuntimeError("HIP error")

    sys.modules["torch"].cuda.get_device_properties = _boom
    assert LlamaCppBackend._rocm_counts_unsized_discrete_gpu(BINARY) is False


def test_cuda_torch_keeps_the_blind_cap(counted, monkeypatch):
    monkeypatch.setattr(LlamaCppBackend, "_torch_is_rocm", staticmethod(lambda t: False))
    assert LlamaCppBackend._rocm_counts_unsized_discrete_gpu(BINARY) is False


def test_a_torch_classified_apu_with_a_generic_name_is_not_listed_as_discrete(gr33n, monkeypatch):
    # Windows names the gfx1036 iGPU "AMD Radeon(TM) Graphics", which the name classifier misses.
    monkeypatch.setattr(LlamaCppBackend, "_rocm_unified_memory_gpu_ids", staticmethod(lambda: {2}))
    monkeypatch.setattr(
        LlamaCppBackend, "_installed_llama_gfx_archs", staticmethod(lambda b = None: None)
    )
    gr33n["read"] = _hip_error
    rows = LlamaCppBackend._get_gpu_memory(BINARY, for_llama_server = True)
    assert [r[0] for r in rows] == [0, 1]


def test_a_torch_import_that_raises_oserror_is_contained(gr33n, monkeypatch):
    import builtins

    real_import = builtins.__import__

    def _import(name, *a, **k):
        if name == "torch":
            raise OSError("libamdhip64.so: cannot open shared object file")
        return real_import(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", _import)
    assert LlamaCppBackend._get_gpu_memory_torch(BINARY, True) == []
    assert llama_cpp._TORCH_GPU_READ_FAILED.get() is False


def test_a_legacy_hip_apu_is_not_listed_as_discrete(gr33n, monkeypatch):
    # gfx1103 on a pre-6.2 runtime: is_integrated unset, so only the unnamed-APU arch set knows it.
    monkeypatch.setattr(
        LlamaCppBackend, "_installed_llama_gfx_archs", staticmethod(lambda b = None: None)
    )
    sys.modules["torch"].cuda.get_device_properties = lambda o: types.SimpleNamespace(
        gcnArchName = "gfx1103" if o == 2 else "gfx1201", name = "AMD Radeon(TM) Graphics"
    )
    gr33n["read"] = _hip_error
    rows = LlamaCppBackend._get_gpu_memory(BINARY, for_llama_server = True)
    assert [r[0] for r in rows] == [0, 1]
