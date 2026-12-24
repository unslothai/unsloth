# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from types import SimpleNamespace

import pytest

import main

_MASKS = (
    "CUDA_VISIBLE_DEVICES",
    "HIP_VISIBLE_DEVICES",
    "ROCR_VISIBLE_DEVICES",
    "GPU_DEVICE_ORDINAL",
)

_RTX_4090 = {
    "vendor": "nvidia",
    "index": 0,
    "name": "NVIDIA GeForce RTX 4090",
    "memory_total_gb": 23.99,
    "source": "nvidia-smi",
}
_R9700 = {
    "vendor": "amd",
    "index": 0,
    "name": None,
    "memory_total_gb": 31.86,
    "source": "sysfs-drm",
}


def _refuse(*args, **kwargs):
    raise AssertionError("this probe must not run")


def _host(
    monkeypatch,
    *,
    torch_backend,
    torch_cards,
    vendors,
    inventory,
    amd_supported = True,
    env = None,
):
    import utils.hardware as hardware
    import utils.hardware.hardware as hw
    import utils.llama_cpp_path_settings as ps
    from core.inference.llama_cpp import LlamaCppBackend

    for name in _MASKS:
        monkeypatch.delenv(name, raising = False)
    for name, value in (env or {}).items():
        monkeypatch.setenv(name, value)
    cards = [
        {
            "index": i,
            "index_kind": "physical",
            "visible_ordinal": i,
            "name": name,
            "memory_total_gb": total,
        }
        for i, (name, total) in enumerate(torch_cards)
    ]
    monkeypatch.setattr(
        hardware,
        "get_backend_visible_gpu_info",
        lambda: {
            "available": bool(cards),
            "backend": torch_backend,
            "index_kind": "physical",
            "devices": cards,
        },
    )
    monkeypatch.setattr(
        hardware,
        "get_visible_gpu_utilization",
        lambda: {
            "available": bool(cards),
            "backend": torch_backend,
            "devices": [{"index": d["index"], "vram_used_gb": 1.0} for d in cards],
        },
    )
    monkeypatch.setattr(hardware, "get_vulkan_inference_gpu_info", lambda: None)
    monkeypatch.setattr(hardware, "get_cross_vendor_inference_gpu_info", lambda: None)
    monkeypatch.setattr(hardware, "get_mixed_vulkan_inference_gpu_info", lambda info: None)
    monkeypatch.setattr(hardware, "amd_driver_warning_report", lambda: {})
    monkeypatch.setattr(LlamaCppBackend, "_is_vulkan_backend", staticmethod(lambda: False))
    monkeypatch.setattr(ps, "host_gpu_vendors", lambda: set(vendors))
    if inventory is None:
        monkeypatch.setattr(hw, "get_physical_gpu_inventory", _refuse)
        monkeypatch.setattr(hw, "_linux_rocm_cards", _refuse)
    else:
        monkeypatch.setattr(
            hw,
            "get_physical_gpu_inventory",
            lambda block = True: {"available": True, "devices": [dict(d) for d in inventory]},
        )
        # Linux reads the AMD rows from KFD instead; same rows, so the answer is the same on every OS.
        monkeypatch.setattr(
            hw,
            "_linux_rocm_cards",
            lambda: [dict(d) for d in inventory if d["vendor"] == "amd"],
        )
    monkeypatch.setattr(hw, "_amd_device_can_establish_a_mismatch", lambda device: amd_supported)
    monkeypatch.setattr(main, "_system_gpu_cache", None)


def _system_gpu():
    gpu, _ = main._get_cached_system_gpu_info(SimpleNamespace(debug = lambda *args: None))
    return gpu


def test_nvidia_only_host_is_unchanged_but_for_the_vendor_tags(monkeypatch):
    _host(
        monkeypatch,
        torch_backend = "cuda",
        torch_cards = [("NVIDIA GeForce RTX 4090", 23.99)],
        vendors = {"nvidia"},
        inventory = None,  # a single-vendor host never starts the inventory probe
    )
    gpu = _system_gpu()

    assert "other_vendor_devices" not in gpu
    (card,) = gpu["devices"]
    assert card["index"] == 0
    assert card["vendor"] == "nvidia"
    assert card["qualified_id"] == "cuda:0"


def test_amd_only_host_is_unchanged_but_for_the_vendor_tags(monkeypatch):
    _host(
        monkeypatch,
        torch_backend = "rocm",
        torch_cards = [("AMD Radeon AI PRO R9700", 31.86)],
        vendors = {"amd"},
        inventory = None,
    )
    gpu = _system_gpu()

    assert "other_vendor_devices" not in gpu
    (card,) = gpu["devices"]
    assert (card["index"], card["vendor"], card["qualified_id"]) == (0, "amd", "rocm:0")


def test_mixed_host_with_cuda_torch_lists_the_amd_card_beside_devices(monkeypatch):
    _host(
        monkeypatch,
        torch_backend = "cuda",
        torch_cards = [("NVIDIA GeForce RTX 4090", 23.99)],
        vendors = {"nvidia", "amd"},
        inventory = [_RTX_4090, _R9700],
    )
    gpu = _system_gpu()

    assert [d["qualified_id"] for d in gpu["devices"]] == ["cuda:0"]
    assert gpu["other_vendor_devices"] == [
        {
            "vendor": "amd",
            "backend": "rocm",
            "index": 0,
            "index_kind": "physical",
            "qualified_id": "rocm:0",
            "name": None,
            "memory_total_gb": 31.86,
            "source": "sysfs-drm",
            "trainable": False,
            "reason": "torch_backend_mismatch",
        }
    ]


def test_mixed_host_with_rocm_torch_lists_the_nvidia_card_beside_devices(monkeypatch):
    _host(
        monkeypatch,
        torch_backend = "rocm",
        torch_cards = [("AMD Radeon AI PRO R9700", 31.86)],
        vendors = {"nvidia", "amd"},
        inventory = [_RTX_4090, _R9700],
    )
    gpu = _system_gpu()

    assert [d["qualified_id"] for d in gpu["devices"]] == ["rocm:0"]
    (other,) = gpu["other_vendor_devices"]
    assert other["qualified_id"] == "cuda:0"
    assert other["name"] == "NVIDIA GeForce RTX 4090"
    assert other["trainable"] is False


def test_emptied_cuda_mask_on_a_mixed_host_hides_both_cards(monkeypatch):
    """HIP reads CUDA_VISIBLE_DEVICES when HIP_ and ROCR_VISIBLE_DEVICES are unset, so the AMD card is hidden too."""
    _host(
        monkeypatch,
        torch_backend = "cuda",
        torch_cards = [],
        vendors = {"nvidia", "amd"},
        inventory = None,
        env = {"CUDA_VISIBLE_DEVICES": ""},
    )
    gpu = _system_gpu()

    assert gpu["devices"] == []
    assert "other_vendor_devices" not in gpu


def test_emptied_cuda_mask_with_a_hip_mask_still_lists_the_amd_card(monkeypatch):
    _host(
        monkeypatch,
        torch_backend = "cuda",
        torch_cards = [],
        vendors = {"nvidia", "amd"},
        inventory = [_RTX_4090, _R9700],
        env = {"CUDA_VISIBLE_DEVICES": "", "HIP_VISIBLE_DEVICES": "0"},
    )
    gpu = _system_gpu()

    assert gpu["devices"] == []
    assert [d["qualified_id"] for d in gpu["other_vendor_devices"]] == ["rocm:0"]


def test_an_amd_card_the_installers_leave_on_cpu_torch_is_not_listed(monkeypatch):
    _host(
        monkeypatch,
        torch_backend = "cuda",
        torch_cards = [("NVIDIA GeForce RTX 4090", 23.99)],
        vendors = {"nvidia", "amd"},
        inventory = [_RTX_4090, _R9700],
        amd_supported = False,
    )
    assert "other_vendor_devices" not in _system_gpu()


def test_a_cpu_torch_leaves_the_cards_to_the_mismatch_report(monkeypatch):
    """physical_devices already lists every card when torch can open none; no second list."""
    _host(
        monkeypatch,
        torch_backend = "cpu",
        torch_cards = [],
        vendors = {"nvidia", "amd"},
        inventory = None,
    )
    assert "other_vendor_devices" not in _system_gpu()


@pytest.mark.parametrize(
    "env, expected",
    [
        ({}, {"nvidia", "amd"}),
        ({"CUDA_VISIBLE_DEVICES": ""}, set()),
        ({"CUDA_VISIBLE_DEVICES": "", "HIP_VISIBLE_DEVICES": "0"}, {"amd"}),
        ({"ROCR_VISIBLE_DEVICES": "-1"}, {"nvidia"}),
    ],
)
def test_reachable_gpu_vendors_applies_the_masks(monkeypatch, env, expected):
    import utils.llama_cpp_path_settings as ps

    monkeypatch.setattr(ps.sys, "platform", "linux")
    for name in _MASKS:
        monkeypatch.delenv(name, raising = False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(ps, "host_gpu_vendors", lambda: {"nvidia", "amd"})

    assert ps.reachable_gpu_vendors() == expected


def test_vulkan_rows_carry_no_vendor_tags():
    from utils.hardware import tag_gpu_vendor
    rows = [{"index": 0, "index_kind": "vulkan", "name": "Vulkan0"}]
    assert tag_gpu_vendor(rows, "vulkan") == rows


@pytest.mark.parametrize(
    "platform, expected", [("linux", {"nvidia"}), ("win32", {"nvidia", "amd"})]
)
def test_an_emptied_rocr_mask_hides_amd_only_where_rocr_exists(monkeypatch, platform, expected):
    import utils.llama_cpp_path_settings as ps

    for name in _MASKS:
        monkeypatch.delenv(name, raising = False)
    monkeypatch.setenv("ROCR_VISIBLE_DEVICES", "")
    monkeypatch.setattr(ps.sys, "platform", platform)
    monkeypatch.setattr(ps, "host_gpu_vendors", lambda: {"nvidia", "amd"})

    assert ps.reachable_gpu_vendors() == expected


def _linux_kfd_host(monkeypatch, cards):
    """A Linux host whose KFD topology lists ``cards`` as (pci, gfx, vram_gb) in node order, beside an NVIDIA card."""
    import utils.hardware.amd as amd
    import utils.hardware.hardware as hw
    import utils.llama_cpp_path_settings as ps

    monkeypatch.setattr(hw, "platform", SimpleNamespace(system = lambda: "Linux"))
    monkeypatch.setattr(ps, "reachable_gpu_vendors", lambda: {"nvidia", "amd"})
    monkeypatch.setattr(hw, "get_physical_gpu_inventory", _refuse)
    monkeypatch.setattr(hw, "_rocm_kfd_gpu_pci_ids", lambda: [pci for pci, _, _ in cards])
    monkeypatch.setattr(amd, "amd_kfd_gpu_gfx_targets", lambda: [gfx for _, gfx, _ in cards])
    monkeypatch.setattr(hw, "_rocm_kfd_render_nodes_openable", lambda: True)
    monkeypatch.setattr(
        hw,
        "_rocm_linux_sysfs_vram_by_pci_gb",
        lambda: {pci: (0.5, total) for pci, _, total in cards if total is not None},
    )
    return hw


def test_linux_amd_rows_take_rocm_ordinals_not_drm_card_numbers(monkeypatch):
    """An Intel iGPU at card0 shares DRM numbering with AMD cards; ROCm still calls the R9700 device 0."""
    hw = _linux_kfd_host(monkeypatch, [("0000:03:00.0", "gfx1201", 31.86)])

    (row,) = hw.other_vendor_gpu_report("cuda")["other_vendor_devices"]
    assert (row["qualified_id"], row["memory_total_gb"]) == ("rocm:0", 31.86)


@pytest.mark.parametrize("gfx", ["gfx1036", "gfx1150", "gfx1151", "gfx1152"])
def test_a_ryzen_igpu_beside_an_nvidia_card_is_not_listed(monkeypatch, gfx):
    """Ryzen iGPUs (Raphael, Strix, Krackan) are in the installers' ROCm list, yet they pass them over beside a discrete card."""
    hw = _linux_kfd_host(monkeypatch, [("0000:7c:00.0", gfx, 0.5)])

    assert hw.other_vendor_gpu_report("cuda") == {}


def test_a_discrete_card_keeps_its_ordinal_after_an_igpu(monkeypatch):
    hw = _linux_kfd_host(
        monkeypatch,
        [("0000:03:00.0", "gfx1201", 31.86), ("0000:7c:00.0", "gfx1036", 0.5)],
    )

    rows = hw.other_vendor_gpu_report("cuda")["other_vendor_devices"]
    assert [row["qualified_id"] for row in rows] == ["rocm:0"]


def test_a_closed_render_node_unmaps_the_linux_amd_rows(monkeypatch):
    """A container given only the second card's render node: ROCm numbers that card 0, KFD still 1."""
    hw = _linux_kfd_host(
        monkeypatch,
        [("0000:03:00.0", "gfx1201", 31.86), ("0000:0a:00.0", "gfx1100", 23.98)],
    )
    report = lambda: hw.other_vendor_gpu_report("cuda")["other_vendor_devices"]
    assert [row["qualified_id"] for row in report()] == ["rocm:0", "rocm:1"]

    monkeypatch.setattr(hw, "_rocm_kfd_render_nodes_openable", lambda: False)
    assert [(row["index"], row["qualified_id"]) for row in report()] == [(None, None)] * 2
    assert [row["memory_total_gb"] for row in report()] == [31.86, 23.98]


def test_disagreeing_kfd_readers_list_nothing(monkeypatch):
    import utils.hardware.amd as amd

    hw = _linux_kfd_host(monkeypatch, [("0000:03:00.0", "gfx1201", 31.86)])
    monkeypatch.setattr(amd, "amd_kfd_gpu_gfx_targets", lambda: None)

    assert hw.other_vendor_gpu_report("cuda") == {}


@pytest.mark.parametrize(
    "card, listed",
    [
        ({"name": "AMD Radeon(TM) 780M Graphics"}, False),
        ({"name": "AMD Radeon(TM) Graphics", "gfx": "gfx1036"}, False),
        ({"name": "AMD Radeon(TM) 890M Graphics"}, False),
        ({"name": "AMD Radeon(TM) 860M Graphics"}, False),
        ({"name": "AMD Radeon(TM) 8060S Graphics"}, False),
        ({"name": "AMD Radeon AI PRO R9700"}, True),
    ],
)
def test_windows_amd_rows_skip_igpus_named_or_tagged(monkeypatch, card, listed):
    """The registry carries AdapterFamily only when the driver wrote one; the name then decides the arch."""
    import utils.hardware.hardware as hw
    import utils.llama_cpp_path_settings as ps

    monkeypatch.setattr(hw, "platform", SimpleNamespace(system = lambda: "Windows"))
    monkeypatch.setattr(ps, "reachable_gpu_vendors", lambda: {"nvidia", "amd"})
    row = {
        "vendor": "amd",
        "index": 0,
        "memory_total_gb": 16.0,
        "source": "directx-registry",
        **card,
    }
    monkeypatch.setattr(
        hw,
        "get_physical_gpu_inventory",
        lambda block = True: {"devices": [dict(_RTX_4090), row]},
    )

    assert bool(hw.other_vendor_gpu_report("cuda")) is listed


def _windows_amd_host(monkeypatch, amd_rows):
    import utils.hardware.hardware as hw
    import utils.llama_cpp_path_settings as ps

    monkeypatch.setattr(hw, "platform", SimpleNamespace(system = lambda: "Windows"))
    monkeypatch.setattr(ps, "reachable_gpu_vendors", lambda: {"nvidia", "amd"})
    monkeypatch.setattr(hw, "_amd_device_can_establish_a_mismatch", lambda device: True)
    rows = [
        {"vendor": "amd", "memory_total_gb": 32.0, "source": "directx-registry", **row}
        for row in amd_rows
    ]
    monkeypatch.setattr(
        hw,
        "get_physical_gpu_inventory",
        lambda block = True: {"devices": [dict(_RTX_4090), *rows]},
    )
    return hw


def test_windows_amd_rows_drop_the_rocm_id_when_luid_order_cannot_match_hip(monkeypatch):
    """DirectX LUID order and HIP order can differ across AMD adapters, and llama-server lists neither LUID nor PCI."""
    hw = _windows_amd_host(
        monkeypatch,
        [
            {"index": 0, "name": "AMD Radeon AI PRO R9700"},
            {"index": 1, "name": "AMD Radeon RX 7900 XTX"},
        ],
    )

    rows = hw.other_vendor_gpu_report("cuda")["other_vendor_devices"]

    assert [r["name"] for r in rows] == ["AMD Radeon AI PRO R9700", "AMD Radeon RX 7900 XTX"]
    assert all(r["index"] is None and r["qualified_id"] is None for r in rows)
    assert all(r["index_kind"] == "unmapped" for r in rows)


def test_windows_igpu_beside_one_amd_card_still_unmaps_it(monkeypatch):
    """HIP enumerates the iGPU too, so the discrete card's HIP ordinal is not known from LUID order."""
    hw = _windows_amd_host(
        monkeypatch,
        [
            {"index": 0, "name": "AMD Radeon(TM) Graphics", "gfx": "gfx1036"},
            {"index": 1, "name": "AMD Radeon AI PRO R9700"},
        ],
    )

    (row,) = hw.other_vendor_gpu_report("cuda")["other_vendor_devices"]

    assert row["name"] == "AMD Radeon AI PRO R9700"
    assert row["qualified_id"] is None


def test_windows_single_amd_card_keeps_its_rocm_id(monkeypatch):
    hw = _windows_amd_host(monkeypatch, [{"index": 0, "name": "AMD Radeon AI PRO R9700"}])

    (row,) = hw.other_vendor_gpu_report("cuda")["other_vendor_devices"]

    assert row["qualified_id"] == "rocm:0"
    assert row["index_kind"] == "physical"
