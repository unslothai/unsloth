# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""No-torch ROCm installs size the AMD card from llama-server --list-devices (#22093)."""

import sys
from types import SimpleNamespace

import pytest

import core.inference.llama_cpp as llama_cpp
import core.training.worker  # noqa: F401 - imported before torch is hidden
import main
from core.inference.llama_cpp import LlamaCppBackend

RX_9070_XT = ("ROCm0", "AMD Radeon RX 9070 XT (16304 MiB, 16152 MiB free)")
BINARY = "/opt/llama/llama-server"
MASK_ENV = (
    "CUDA_VISIBLE_DEVICES",
    "HIP_VISIBLE_DEVICES",
    "ROCR_VISIBLE_DEVICES",
    "GPU_DEVICE_ORDINAL",
)


@pytest.fixture
def chat_only_rocm_host(monkeypatch):
    """Returns the list-devices calls."""
    from utils.hardware import gpu_query, mig

    monkeypatch.setitem(sys.modules, "torch", None)  # `import torch` raises ImportError
    for name in MASK_ENV:
        monkeypatch.delenv(name, raising = False)
    monkeypatch.delenv("UNSLOTH_LLAMA_HIP_LIST_DEVICES", raising = False)
    monkeypatch.setattr(llama_cpp, "_hip_inventory_cache", {}, raising = False)
    monkeypatch.setattr(mig, "visible_devices", lambda **_k: None)

    def _no_nvidia_smi(*_a, **_k):
        raise FileNotFoundError("nvidia-smi")

    monkeypatch.setattr(gpu_query, "run_nvidia_smi", _no_nvidia_smi)
    monkeypatch.setattr(LlamaCppBackend, "_get_gpu_memory_nvml", staticmethod(lambda: []))
    monkeypatch.setattr(LlamaCppBackend, "_is_vulkan_backend", staticmethod(lambda b = None: False))
    monkeypatch.setattr(
        LlamaCppBackend, "_is_sycl_only_backend", staticmethod(lambda b = None: False)
    )
    monkeypatch.setattr(
        LlamaCppBackend,
        "_installed_ggml_backends",
        staticmethod(lambda b = None: frozenset({"base", "cpu", "hip"})),
    )
    monkeypatch.setattr(LlamaCppBackend, "_find_llama_server_binary", staticmethod(lambda: BINARY))
    listed = {"rows": [RX_9070_XT], "calls": []}

    def _rows(binary, env = None):
        listed["calls"].append(binary)
        return list(listed["rows"])

    monkeypatch.setattr(LlamaCppBackend, "_run_list_device_rows", staticmethod(_rows))
    return listed


def test_the_load_plan_sizes_the_card_llama_server_lists(chat_only_rocm_host):
    assert LlamaCppBackend._get_gpu_memory(BINARY, for_llama_server = True) == [(0, 16152, 16304)]
    assert LlamaCppBackend._get_gpu_free_memory(BINARY) == [(0, 16152)]


def test_settings_shows_the_card_on_a_no_torch_rocm_install(chat_only_rocm_host, monkeypatch):
    import utils.hardware as hardware
    import utils.hardware.hardware as hw

    monkeypatch.setattr(hw, "sys", SimpleNamespace(platform = "win32"))
    monkeypatch.setattr(hw, "get_device", lambda: hw.DeviceType.CPU)
    monkeypatch.setattr(hw, "IS_ROCM", False)
    monkeypatch.setattr(hw, "_installed_llama_backend", lambda: "rocm")
    monkeypatch.setattr(
        hardware, "get_backend_visible_gpu_info", lambda: {"available": False, "devices": []}
    )
    monkeypatch.setattr(hardware, "get_visible_gpu_utilization", lambda: {"devices": []})
    monkeypatch.setattr(hardware, "get_vulkan_inference_gpu_info", lambda: None)
    monkeypatch.setattr(main, "_system_gpu_cache", None)

    gpu, inference_gpu = main._get_cached_system_gpu_info(SimpleNamespace(debug = lambda *a: None))

    assert gpu["available"] is False
    assert inference_gpu["available"] is True
    assert inference_gpu["backend"] == "rocm"
    assert inference_gpu["gguf_gpu_ids_supported"] is False
    [card] = inference_gpu["devices"]
    assert card["name"] == "AMD Radeon RX 9070 XT"
    assert card["memory_total_gb"] == round(16304 / 1024, 2)
    # Windows HIP free ignores other processes, so usage is reported unknown, not 0.
    assert card["vram_used_gb"] is None


def test_settings_polls_reuse_one_listing(chat_only_rocm_host, monkeypatch):
    import utils.hardware.hardware as hw

    monkeypatch.setattr(hw, "get_device", lambda: hw.DeviceType.CPU)
    monkeypatch.setattr(hw, "_installed_llama_backend", lambda: "rocm")
    assert hw.get_cross_vendor_inference_gpu_info()["devices"]
    assert hw.get_cross_vendor_inference_gpu_info()["devices"]
    assert chat_only_rocm_host["calls"] == [BINARY]


def test_the_inventory_is_cached_between_display_polls(chat_only_rocm_host):
    from utils.hardware import gpu_query
    with gpu_query.display_reads():
        assert LlamaCppBackend.hip_device_inventory(BINARY)
        assert LlamaCppBackend.hip_device_inventory(BINARY)
    assert chat_only_rocm_host["calls"] == [BINARY]


def test_placement_and_settle_reads_never_take_the_display_cache(chat_only_rocm_host):
    from utils.hardware import gpu_query

    with gpu_query.display_reads():
        LlamaCppBackend.hip_device_inventory(BINARY)
    LlamaCppBackend.hip_device_inventory(BINARY)
    with gpu_query.display_reads(), gpu_query.fresh_reads():
        LlamaCppBackend.hip_device_inventory(BINARY)
    assert chat_only_rocm_host["calls"] == [BINARY] * 3


def test_an_apu_only_listing_is_cached_so_polls_do_not_respawn(chat_only_rocm_host):
    from utils.hardware import gpu_query

    chat_only_rocm_host["rows"] = [
        ("ROCm0", "AMD Radeon(TM) 8060S Graphics (65536 MiB, 65000 MiB free)")
    ]
    with gpu_query.display_reads():
        assert LlamaCppBackend.hip_device_inventory(BINARY) == []
        assert LlamaCppBackend.hip_device_inventory(BINARY) == []
    assert chat_only_rocm_host["calls"] == [BINARY]


@pytest.mark.parametrize(
    "name", ["HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"]
)
def test_a_numeric_visibility_mask_sizes_the_card_it_shows(chat_only_rocm_host, monkeypatch, name):
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setenv(name, "0")
    assert LlamaCppBackend._get_gpu_memory(BINARY) == [(0, 16152, 16304)]
    assert chat_only_rocm_host["calls"] == [BINARY]


@pytest.mark.parametrize("platform", ["linux", "win32"])
@pytest.mark.parametrize(
    "name", ["HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"]
)
def test_the_masked_inventory_kill_switch_keeps_the_old_unsized_plan(
    chat_only_rocm_host, monkeypatch, name, platform
):
    monkeypatch.setattr(sys, "platform", platform)
    monkeypatch.setenv("UNSLOTH_HIP_MASKED_INVENTORY", "off")
    monkeypatch.setenv(name, "0")
    assert LlamaCppBackend._get_gpu_memory(BINARY) == []
    assert chat_only_rocm_host["calls"] == []


def test_an_apu_keeps_the_old_unsized_plan(chat_only_rocm_host):
    chat_only_rocm_host["rows"] = [
        ("ROCm0", "AMD Radeon(TM) 8060S Graphics (65536 MiB, 65000 MiB free)")
    ]
    assert LlamaCppBackend._get_gpu_memory(BINARY) == []


def test_the_kill_switch_turns_it_off(chat_only_rocm_host, monkeypatch):
    monkeypatch.setenv("UNSLOTH_LLAMA_HIP_LIST_DEVICES", "0")
    assert LlamaCppBackend._get_gpu_memory(BINARY) == []
    assert chat_only_rocm_host["calls"] == []


def test_a_non_hip_build_never_spawns_the_probe(chat_only_rocm_host, monkeypatch):
    monkeypatch.setattr(
        LlamaCppBackend,
        "_installed_ggml_backends",
        staticmethod(lambda b = None: frozenset({"base", "cpu", "cuda"})),
    )
    assert LlamaCppBackend.hip_device_inventory(BINARY) == []
    assert chat_only_rocm_host["calls"] == []


def test_a_rocm_torch_keeps_its_own_arms(chat_only_rocm_host, monkeypatch):
    fake_torch = SimpleNamespace(version = SimpleNamespace(hip = "7.2"), __version__ = "2.9.0+rocm7.2")
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    assert LlamaCppBackend.hip_device_inventory(BINARY) == []
    assert chat_only_rocm_host["calls"] == []


def test_a_failed_or_foreign_listing_reads_as_no_device(chat_only_rocm_host, monkeypatch):
    chat_only_rocm_host["rows"] = [("Vulkan0", "AMD Radeon RX 9070 XT (16304 MiB, 16152 MiB free)")]
    assert LlamaCppBackend.hip_device_inventory(BINARY) == []
    chat_only_rocm_host["rows"] = [("ROCm0", "AMD Radeon RX 9070 XT")]
    assert LlamaCppBackend.hip_device_inventory(BINARY) == []
    monkeypatch.setattr(
        LlamaCppBackend, "_run_list_device_rows", staticmethod(lambda b, env = None: None)
    )
    assert LlamaCppBackend.hip_device_inventory(BINARY) == []
    assert llama_cpp._hip_inventory_cache == {}


GIB = 1024**3
R9700 = "AMD Radeon AI PRO R9700 (32624 MiB, 32400 MiB free)"


def _windows_usage(
    monkeypatch,
    records,
    useds,
    util = None,
    temp = None,
):
    """``records``: DirectX names by LUID. ``useds``: Dedicated Usage by LUID, absent = no counter."""
    import utils.hardware.hardware as hw

    monkeypatch.setattr(hw, "sys", SimpleNamespace(platform = "win32"))
    monkeypatch.setattr(hw, "get_device", lambda: hw.DeviceType.CPU)
    monkeypatch.setattr(hw, "_installed_llama_backend", lambda: "rocm")
    monkeypatch.setattr(
        hw,
        "_windows_amd_adapter_records_by_luid",
        lambda *_a, **_k: {luid: {"name": name} for luid, name in records.items()},
    )
    monkeypatch.setattr(
        hw, "_rocm_windows_adapter_memory_bytes", lambda luid, names: useds.get(luid)
    )
    monkeypatch.setattr(hw, "_rocm_windows_perf_counter_gpu_util_pct", (util or {}).get)
    monkeypatch.setattr(hw, "_rocm_windows_d3dkmt_temperature_c", (temp or {}).get)
    return hw.get_cross_vendor_inference_gpu_info()


@pytest.mark.parametrize(
    "records, useds",
    [
        ({0x42: "AMD Radeon(TM) RX 9070 XT"}, {0x42: 4 * GIB}),
        # An iGPU that llama-server does not list.
        (
            {0x42: "AMD Radeon RX 9070 XT", 0x7: "AMD Radeon(TM) Graphics"},
            {0x42: 4 * GIB, 0x7: GIB},
        ),
        # The record of a removed card.
        ({0x10: "AMD Radeon RX 9070 XT", 0x42: "AMD Radeon RX 9070 XT"}, {0x42: 4 * GIB}),
    ],
)
def test_windows_usage_load_and_temperature_without_torch(
    chat_only_rocm_host, monkeypatch, records, useds
):
    info = _windows_usage(
        monkeypatch, records, useds, util = {0x42: 82.5}, temp = {0x10: 99.0, 0x42: 61.0, 0x7: 45.0}
    )
    [card] = info["devices"]
    assert card["vram_used_gb"] == 4.0
    assert card["vram_free_gb"] == 11.92
    assert card["vram_utilization_pct"] == 25.1
    assert card["gpu_utilization_pct"] == 82.5
    assert card["temperature_c"] == 61.0
    assert info["vram_used_gb_aggregate"] == 4.0


@pytest.mark.parametrize(
    "records, useds",
    [
        ({}, {}),
        ({0x42: "AMD Radeon RX 9070 XT"}, {}),
        # A mask hides one of two cards of the same model.
        (
            {0x10: "AMD Radeon RX 9070 XT", 0x42: "AMD Radeon RX 9070 XT"},
            {0x10: GIB, 0x42: 4 * GIB},
        ),
        ({0x42: "AMD Radeon RX 9070 XT"}, {0x42: 20 * GIB}),
    ],
)
def test_windows_usage_that_cannot_be_matched_stays_unknown(
    chat_only_rocm_host, monkeypatch, records, useds
):
    info = _windows_usage(monkeypatch, records, useds)
    [card] = info["devices"]
    assert card["memory_total_gb"] == 15.92
    assert card["vram_used_gb"] is None
    assert info["vram_used_gb_aggregate"] is None


def test_two_cards_of_the_same_model_only_get_a_total(chat_only_rocm_host, monkeypatch):
    chat_only_rocm_host["rows"] = [("ROCm0", R9700), ("ROCm1", R9700)]
    info = _windows_usage(
        monkeypatch,
        {0x10: "AMD Radeon AI PRO R9700", 0x20: "AMD Radeon AI PRO R9700"},
        {0x10: 20 * GIB, 0x20: 2 * GIB},
        util = {0x10: 90.0, 0x20: 1.0},
    )
    for card in info["devices"]:
        assert card["vram_used_gb"] is None
        assert "gpu_utilization_pct" not in card
    assert info["vram_used_gb_aggregate"] == 22.0


def test_a_card_filled_to_the_last_mib_still_reads(chat_only_rocm_host, monkeypatch):
    info = _windows_usage(
        monkeypatch, {0x42: "AMD Radeon RX 9070 XT"}, {0x42: 16304 * 1024**2 - 4096}
    )
    [card] = info["devices"]
    assert (card["vram_used_gb"], card["vram_free_gb"]) == (15.92, 0.0)


def test_a_pc_with_other_makes_reads_only_the_amd_card(chat_only_rocm_host, monkeypatch):
    import utils.hardware.hardware as hw
    from test_rocm_windows_vram_7072 import _fake_winreg

    cards = [
        (0x10DE, 0x1, "NVIDIA GeForce RTX 4090"),
        (0x8086, 0x2, "Intel(R) UHD Graphics"),
        (0x1002, 0x3, "AMD Radeon(TM) Graphics"),
        (0x1002, 0x4, "AMD Radeon RX 9070 XT"),
        (0x1002, 0x5, "AMD Radeon RX 9070 XT"),  # removed: no counter
    ]
    registry = {
        f"{{{luid}}}": {"VendorId": vendor, "AdapterLuid": luid, "Description": name}
        for vendor, luid, name in cards
    }
    asked = []

    def samples(*counters, instance = "*"):
        asked.append((counters, instance))
        return [(instance, float(4 * GIB))] if "_0x00000004*" in instance else []

    monkeypatch.setitem(sys.modules, "winreg", _fake_winreg(registry))
    monkeypatch.setattr(hw, "sys", SimpleNamespace(platform = "win32"))
    monkeypatch.setattr(hw, "platform", SimpleNamespace(system = lambda: "Windows"))
    monkeypatch.setattr(hw, "get_device", lambda: hw.DeviceType.CUDA)
    monkeypatch.setattr(hw, "IS_ROCM", False)
    monkeypatch.setattr(hw, "_installed_llama_backend", lambda: "rocm")
    monkeypatch.setattr(hw, "_windows_gpu_memory_samples", samples)
    monkeypatch.setattr(hw, "_rocm_windows_perf_counter_gpu_util_pct", {0x4: 50.0}.get)
    monkeypatch.setattr(hw, "_rocm_windows_d3dkmt_temperature_c", {0x4: 60.0}.get)
    [card] = hw.get_cross_vendor_inference_gpu_info()["devices"]
    assert (card["vram_used_gb"], card["gpu_utilization_pct"], card["temperature_c"]) == (
        4.0,
        50.0,
        60.0,
    )
    assert asked == [
        (("Dedicated Usage",), "*luid_0x00000000_0x00000004*"),
        (("Dedicated Usage",), "*luid_0x00000000_0x00000005*"),
    ]


def test_two_different_cards_each_get_their_own_usage(chat_only_rocm_host, monkeypatch):
    chat_only_rocm_host["rows"] = [
        ("ROCm0", "AMD Radeon RX 5700 XT (8176 MiB, 8000 MiB free)"),
        ("ROCm1", "AMD Radeon RX6500 XT (4080 MiB, 4000 MiB free)"),
    ]
    info = _windows_usage(
        monkeypatch,
        {0x1: "AMD Radeon RX 6500 XT", 0x2: "AMD Radeon RX 5700 XT"},
        {0x1: GIB, 0x2: 3 * GIB},
        util = {0x1: 0.0, 0x2: 9.0},
    )
    assert [(d["vram_used_gb"], d["gpu_utilization_pct"]) for d in info["devices"]] == [
        (3.0, 9.0),
        (1.0, 0.0),
    ]
    assert info["vram_used_gb_aggregate"] == 4.0


NO_GPU = {"gpu_name": None, "vram_total_gb": None, "vram_free_gb": None}


def _hardware_body(
    monkeypatch,
    include_details,
    summary = NO_GPU,
    visible = (),
):
    import utils.audio_cpp_update as audio_cpp_update
    import utils.hardware as hardware
    import utils.llama_cpp_update as llama_cpp_update

    visible_info = {"available": bool(visible), "devices": list(visible)}
    monkeypatch.setattr(main, "get_backend_visible_gpu_info", lambda: visible_info)
    monkeypatch.setattr(hardware, "get_gpu_summary", lambda: dict(summary))
    for name in ("get_package_versions", "export_capability", "video_capability"):
        monkeypatch.setattr(hardware, name, dict)
    monkeypatch.setattr(llama_cpp_update, "get_installed_llama_version", lambda: None)
    monkeypatch.setattr(audio_cpp_update, "get_installed_audio_cpp_version", lambda: None)
    return main.get_hardware_info(include_details = include_details, current_subject = "test")


@pytest.mark.parametrize("include_details", [False, True])
def test_the_hardware_endpoint_names_the_rocm_card(
    chat_only_rocm_host, monkeypatch, include_details
):
    import utils.hardware.hardware as hw

    monkeypatch.setattr(hw, "get_device", lambda: hw.DeviceType.CPU)
    monkeypatch.setattr(hw, "_installed_llama_backend", lambda: "rocm")
    monkeypatch.setattr(main, "_system_gpu_cache", None)
    body = _hardware_body(monkeypatch, include_details)
    assert body["gpu"] == {
        "gpu_name": "AMD Radeon RX 9070 XT",
        "vram_total_gb": 15.92,
        "vram_free_gb": None,
    }
    if include_details:
        assert [g["name"] for g in body["gpus"]] == ["AMD Radeon RX 9070 XT"]


def _inventory(monkeypatch, *devices):
    monkeypatch.setattr(
        main, "_get_cached_system_gpu_info", lambda _logger: ({}, {"devices": list(devices)})
    )


def test_the_hardware_endpoint_skips_cards_that_borrow_ram(monkeypatch):
    igpu = {
        "name": "AMD Radeon 780M",
        "memory_total_gb": 48.0,
        "shared_memory": True,
        "visible_ordinal": 0,
    }
    card = {"name": "AMD Radeon RX 7600", "memory_total_gb": 8.0, "visible_ordinal": 1}
    _inventory(monkeypatch, igpu)
    body = _hardware_body(monkeypatch, True)
    assert (body["gpu"], body["gpus"]) == (NO_GPU, [])
    _inventory(monkeypatch, igpu, card)
    body = _hardware_body(monkeypatch, True)
    assert body["gpu"]["gpu_name"] == "AMD Radeon RX 7600"
    assert [g["name"] for g in body["gpus"]] == ["AMD Radeon RX 7600"]


def test_the_hardware_endpoint_keeps_the_torch_answer(monkeypatch):
    monkeypatch.setattr(
        main, "_get_cached_system_gpu_info", lambda _logger: pytest.fail("torch sees the GPU")
    )
    summary = {"gpu_name": "RTX 4090", "vram_total_gb": 24.0, "vram_free_gb": 20.0}
    body = _hardware_body(
        monkeypatch, True, summary, [{"name": "RTX 4090", "memory_total_gb": 24.0}]
    )
    assert body["gpu"] == summary
    assert [g["name"] for g in body["gpus"]] == ["RTX 4090"]
