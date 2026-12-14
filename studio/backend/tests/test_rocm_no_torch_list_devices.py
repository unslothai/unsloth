# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A chat-only (no-torch) install with a ROCm llama.cpp sizes and shows its AMD card from
llama-server's own --list-devices (#22093): the amd-smi and torch arms both need ROCm torch."""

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
    """Windows ROCm prebuilt, no torch, no nvidia-smi / NVML, no mask; returns the list-devices calls."""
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
def test_a_visibility_mask_keeps_the_old_unsized_plan(chat_only_rocm_host, monkeypatch, name):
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


def test_settings_usage_comes_from_windows_adapter_counters(chat_only_rocm_host, monkeypatch):
    """A no-torch Windows install still moves the Settings bars: the adapter counters are keyed by
    the DirectX LUID, so they need no ROCm torch (#22093 follow-up)."""
    import utils.hardware.hardware as hw

    luid = 0x42
    monkeypatch.setattr(hw.sys, "platform", "win32")
    monkeypatch.setattr(hw.platform, "system", lambda: "Windows")
    monkeypatch.setattr(hw, "get_device", lambda: hw.DeviceType.CPU)
    monkeypatch.setattr(hw, "_installed_llama_backend", lambda: "rocm")
    monkeypatch.setattr(hw, "_windows_live_adapter_names", lambda: None)
    monkeypatch.setattr(
        hw,
        "_windows_amd_adapter_records_by_luid",
        lambda *_a, **_k: {
            luid: {"name": "AMD Radeon RX 9070 XT", "gfx": "gfx1201"},
        },
    )
    used = int(4 * 1024**3)
    monkeypatch.setattr(
        hw,
        "_rocm_windows_perf_counter_vram_by_adapter",
        lambda *_a, **_k: [(f"luid_0x00000000_0x{luid:08x}_phys_0", used)],
    )
    monkeypatch.setattr(hw, "_rocm_windows_perf_counter_gpu_util_pct", lambda _luid: 82.5)
    monkeypatch.setattr(hw, "_rocm_windows_d3dkmt_temperature_c", lambda _luid: 61.0)

    info = hw.get_cross_vendor_inference_gpu_info()

    [card] = info["devices"]
    assert card["name"] == "AMD Radeon RX 9070 XT"
    assert card["vram_used_gb"] == round(used / 1024**3, 2)
    assert card["vram_free_gb"] == round((16304 * 1024**2 - used) / 1024**3, 2)
    assert card["gpu_utilization_pct"] == 82.5
    assert card["temperature_c"] == 61.0
    assert info["vram_used_gb_aggregate"] == round(used / 1024**3, 2)


def test_a_counter_that_cannot_join_still_leaves_a_usable_card(chat_only_rocm_host, monkeypatch):
    import utils.hardware.hardware as hw

    monkeypatch.setattr(hw.sys, "platform", "win32")
    monkeypatch.setattr(hw.platform, "system", lambda: "Windows")
    monkeypatch.setattr(hw, "get_device", lambda: hw.DeviceType.CPU)
    monkeypatch.setattr(hw, "_installed_llama_backend", lambda: "rocm")
    monkeypatch.setattr(hw, "_windows_live_adapter_names", lambda: None)
    monkeypatch.setattr(hw, "_windows_amd_adapter_records_by_luid", lambda *_a, **_k: {})
    monkeypatch.setattr(
        hw,
        "_rocm_windows_perf_counter_vram_by_adapter",
        lambda *_a, **_k: pytest.fail("no registry record means no LUID to join on"),
    )

    info = hw.get_cross_vendor_inference_gpu_info()

    [card] = info["devices"]
    assert card["vram_used_gb"] is None
    assert "vram_used_gb_aggregate" not in info


def test_the_first_run_wizard_reads_the_rocm_card(chat_only_rocm_host, monkeypatch):
    """The wizard calls /api/system/hardware, which used to summarize only torch's GPU (#22093)."""
    import utils.audio_cpp_update as audio_cpp_update
    import utils.hardware as hardware
    import utils.hardware.hardware as hw
    import utils.llama_cpp_update as llama_cpp_update
    import main

    monkeypatch.setattr(hw, "get_device", lambda: hw.DeviceType.CPU)
    monkeypatch.setattr(hw, "_installed_llama_backend", lambda: "rocm")
    monkeypatch.setattr(
        hardware,
        "get_backend_visible_gpu_info",
        lambda: {"available": False, "devices": []},
    )
    monkeypatch.setattr(
        hardware,
        "get_gpu_summary",
        lambda: {"gpu_name": None, "vram_total_gb": None, "vram_free_gb": None},
    )
    monkeypatch.setattr(hardware, "get_package_versions", lambda: {})
    monkeypatch.setattr(hardware, "export_capability", lambda: {})
    monkeypatch.setattr(hardware, "video_capability", lambda: {})
    monkeypatch.setattr(llama_cpp_update, "get_installed_llama_version", lambda: "b13042-mix")
    monkeypatch.setattr(audio_cpp_update, "get_installed_audio_cpp_version", lambda: None)

    body = main.get_hardware_info(include_details = True, current_subject = "test")

    assert body["gpu"]["gpu_name"] == "AMD Radeon RX 9070 XT"
    assert body["gpu"]["vram_total_gb"] == round(16304 / 1024, 2)
    # Inference-only capacity: the training method picker must not size a CPU-backend train on it.
    assert body["gpu"]["vram_free_gb"] is None
    [card] = body["gpus"]
    assert card["name"] == "AMD Radeon RX 9070 XT"
    assert body["llama_cpp"] == "b13042-mix"


R9700 = "AMD Radeon AI PRO R9700 (32624 MiB, 32400 MiB free)"


def _windows_counters(
    monkeypatch,
    records,
    useds,
    *,
    util = None,
    temp = None,
):
    """A torch-free Windows host: DirectX records by LUID, Dedicated Usage counters by LUID."""
    import utils.hardware.hardware as hw

    monkeypatch.setattr(hw.sys, "platform", "win32")
    monkeypatch.setattr(hw.platform, "system", lambda: "Windows")
    monkeypatch.setattr(hw, "get_device", lambda: hw.DeviceType.CPU)
    monkeypatch.setattr(hw, "_installed_llama_backend", lambda: "rocm")
    monkeypatch.setattr(hw, "_windows_live_adapter_names", lambda: None)
    monkeypatch.setattr(hw, "_windows_amd_adapter_records_by_luid", lambda *_a, **_k: records)
    monkeypatch.setattr(
        hw,
        "_rocm_windows_perf_counter_vram_by_adapter",
        lambda *_a, **_k: [(f"luid_0x00000000_0x{luid:08x}_phys_0", used) for luid, used in useds],
    )
    monkeypatch.setattr(
        hw, "_rocm_windows_perf_counter_gpu_util_pct", lambda luid: (util or {}).get(luid)
    )
    monkeypatch.setattr(
        hw, "_rocm_windows_d3dkmt_temperature_c", lambda luid: (temp or {}).get(luid)
    )
    return hw


def test_two_same_model_cards_keep_per_card_usage_unknown(chat_only_rocm_host, monkeypatch):
    """Dual R9700: nothing ties ROCm0/ROCm1 to a LUID, so only the aggregate is known (#7452)."""
    chat_only_rocm_host["rows"] = [("ROCm0", R9700), ("ROCm1", R9700)]
    gib = 1024**3
    hw = _windows_counters(
        monkeypatch,
        {0x10: {"name": "AMD Radeon AI PRO R9700"}, 0x20: {"name": "AMD Radeon AI PRO R9700"}},
        [(0x10, 20 * gib), (0x20, 2 * gib)],
        util = {0x10: 90.0, 0x20: 1.0},
        temp = {0x10: 70.0, 0x20: 35.0},
    )

    info = hw.get_cross_vendor_inference_gpu_info()

    for card in info["devices"]:
        assert card.get("vram_used_gb") is None
        assert "gpu_utilization_pct" not in card
        assert "temperature_c" not in card
    assert info["vram_used_gb_aggregate"] == 22.0


def test_trademark_spelling_still_joins_the_card(chat_only_rocm_host, monkeypatch):
    """DirectX takes the INF description ("Radeon(TM)"), HIP the ASIC name: same card."""
    gib = 1024**3
    hw = _windows_counters(
        monkeypatch,
        {0x42: {"name": "AMD Radeon(TM) RX 9070 XT"}},
        [(0x42, 4 * gib)],
        util = {0x42: 50.0},
    )

    info = hw.get_cross_vendor_inference_gpu_info()

    [card] = info["devices"]
    assert card["vram_used_gb"] == 4.0
    assert card["gpu_utilization_pct"] == 50.0
    assert info["vram_used_gb_aggregate"] == 4.0


def test_an_igpu_beside_the_card_does_not_blank_it(chat_only_rocm_host, monkeypatch):
    """A Ryzen iGPU is an AMD adapter llama-server does not list; its counter is not the card's."""
    gib = 1024**3
    hw = _windows_counters(
        monkeypatch,
        {0x42: {"name": "AMD Radeon RX 9070 XT"}, 0x7: {"name": "AMD Radeon(TM) Graphics"}},
        [(0x42, 4 * gib), (0x7, 1 * gib)],
        temp = {0x42: 60.0, 0x7: 45.0},
    )

    info = hw.get_cross_vendor_inference_gpu_info()

    [card] = info["devices"]
    assert card["vram_used_gb"] == 4.0
    assert card["temperature_c"] == 60.0
    assert info["vram_used_gb_aggregate"] == 4.0


def test_a_stale_record_of_the_same_model_does_not_take_the_card(chat_only_rocm_host, monkeypatch):
    """A swapped-out card leaves its registry record but no live counter."""
    gib = 1024**3
    hw = _windows_counters(
        monkeypatch,
        {0x10: {"name": "AMD Radeon RX 9070 XT"}, 0x42: {"name": "AMD Radeon RX 9070 XT"}},
        [(0x42, 4 * gib)],
        temp = {0x10: 99.0, 0x42: 60.0},
    )

    info = hw.get_cross_vendor_inference_gpu_info()

    [card] = info["devices"]
    assert card["vram_used_gb"] == 4.0
    assert card["temperature_c"] == 60.0


def test_two_different_cards_each_get_their_own_usage(chat_only_rocm_host, monkeypatch):
    """HIP says "RX6500 XT" where DirectX says "RX 6500 XT"; one miss must not blank both cards."""
    chat_only_rocm_host["rows"] = [
        ("ROCm0", "AMD Radeon RX 5700 XT (8176 MiB, 8000 MiB free)"),
        ("ROCm1", "AMD Radeon RX6500 XT (4080 MiB, 4000 MiB free)"),
    ]
    gib = 1024**3
    hw = _windows_counters(
        monkeypatch,
        {0x10202: {"name": "AMD Radeon RX 5700 XT"}, 0xE16E: {"name": "AMD Radeon RX 6500 XT"}},
        [(0x10202, 3 * gib), (0xE16E, 1 * gib)],
        util = {0x10202: 9.0, 0xE16E: 0.0},
        temp = {0x10202: 44.0, 0xE16E: 43.0},
    )

    info = hw.get_cross_vendor_inference_gpu_info()

    big, small = info["devices"]
    assert (big["vram_used_gb"], big["gpu_utilization_pct"], big["temperature_c"]) == (
        3.0,
        9.0,
        44.0,
    )
    assert (small["vram_used_gb"], small["gpu_utilization_pct"], small["temperature_c"]) == (
        1.0,
        0.0,
        43.0,
    )
    assert info["vram_used_gb_aggregate"] == 4.0
