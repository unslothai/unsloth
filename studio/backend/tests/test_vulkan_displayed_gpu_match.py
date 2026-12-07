# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Which Vulkan inference devices are the cards the Live monitor's VRAM bar shows."""

from utils.hardware import hardware, mark_displayed_vulkan_devices, nvidia


def _marks(
    displayed,
    vulkan_devices,
    backend = "rocm",
):
    gpu = {
        "backend": backend,
        "available": bool(displayed),
        "devices": [{"index": i, **d} for i, d in enumerate(displayed)],
    }
    info = {
        "backend": "vulkan",
        "devices": [
            {"index": i, "shared_memory": False, **d} for i, d in enumerate(vulkan_devices)
        ],
    }
    mark_displayed_vulkan_devices(gpu, info)
    return [d["is_displayed_gpu"] for d in info["devices"]]


XTX = {"name": "AMD Radeon RX 7900 XTX"}


def test_the_same_card_through_two_apis_is_displayed():
    # The RADV driver tag and trademark marks do not hide the match.
    assert _marks([XTX], [{"name": "AMD Radeon RX 7900 XTX (RADV NAVI31)"}]) == [True]


def test_a_name_proves_a_match_never_a_mismatch():
    # Another model, or one card's name formatted differently by another API: unknown, not elsewhere.
    assert _marks(
        [{"name": "NVIDIA GeForce RTX 3090"}], [{"name": "NVIDIA GeForce RTX 3090 Ti"}]
    ) == [None]
    # An iGPU is never a displayed card.
    assert _marks([XTX], [XTX, {"name": "AMD Radeon(TM) Graphics", "shared_memory": True}]) == [
        True,
        False,
    ]


def test_a_name_that_cannot_single_out_one_card_proves_nothing(monkeypatch):
    # Two identical cards, torch shows one; an unnamed device ("Vulkan<i>") or display row; a masked list.
    assert _marks([XTX], [XTX, XTX]) == [None, None]
    assert _marks([XTX], [{"name": "Vulkan0"}, XTX]) == [None, None]
    assert _marks([{"name": ""}], [XTX]) == [None]
    monkeypatch.setenv("GGML_VK_VISIBLE_DEVICES", "1")
    assert _marks([XTX], [XTX]) == [None]
    monkeypatch.delenv("GGML_VK_VISIBLE_DEVICES")
    # Mesa keeps only the selected device when the selector ends in "!"; without it, it only reorders.
    monkeypatch.setenv("DRI_PRIME", "pci-0000_06_00_0!")
    assert _marks([XTX], [XTX]) == [None]
    monkeypatch.setenv("DRI_PRIME", "1")
    assert _marks([XTX], [XTX]) == [True]
    monkeypatch.setenv("MESA_VK_DEVICE_SELECT_FORCE_DEFAULT_DEVICE", "0")
    assert _marks([XTX], [XTX]) == [True]
    monkeypatch.setenv("MESA_VK_DEVICE_SELECT_FORCE_DEFAULT_DEVICE", "1")
    assert _marks([XTX], [XTX]) == [None]


def test_nvidia_bus_ids_decide_whatever_the_names(monkeypatch):
    monkeypatch.setattr(nvidia, "get_pci_bus_ids", lambda: {0: (0, "05:00.0")})
    displayed = [{"name": "NVIDIA GeForce RTX 3070", "index_kind": "physical"}]
    vulkan = [
        {"name": "NVIDIA RTX 3070 (Vulkan)", "pci_id": "0000:05:00.0"},
        {"name": "NVIDIA GeForce RTX 3070", "pci_id": "0000:06:00.0"},
    ]
    assert _marks(displayed, vulkan, backend = "cuda") == [True, False]
    # Each known bus id decides its own row; one without an id stays unknown, even if its name matches.
    vulkan = [
        {"name": "NVIDIA GeForce RTX 3070", "pci_id": "0000:06:00.0"},
        {"name": "NVIDIA GeForce RTX 3070"},
    ]
    assert _marks(displayed, vulkan, backend = "cuda") == [False, None]


def test_unified_memory_and_an_unread_device_type_are_never_billed_as_vram():
    # ROCm torch shows an 8060S APU as unified memory beside a discrete card; Vulkan could not type the APU.
    displayed = [XTX, {"name": "AMD Radeon 8060S Graphics", "unified_memory": True}]
    vulkan = [XTX, {"name": "AMD Radeon 8060S Graphics", "type_known": False}]
    assert _marks(displayed, vulkan) == [True, None]
    # Two identical cards, torch shows one, Vulkan could not type one: either may be the shown one.
    assert _marks([XTX], [{**XTX, "type_known": False}, XTX]) == [None, None]


def test_without_a_torch_gpu_the_vulkan_cards_are_the_displayed_ones():
    vulkan = [
        XTX,
        {"name": "AMD Radeon(TM) Graphics", "shared_memory": True},
        {"name": "X", "type_known": False},
    ]
    assert _marks([], vulkan) == [True, False, None]


def test_the_inventory_carries_what_placement_reads():
    row = {"index": 0, "name": "X", "is_igpu": False, "free_mib": 1024, "total_mib": 2048}
    device = hardware._vulkan_inference_device(
        {**row, "pci_id": "0000:01:00.0", "type_known": True}, lambda f, _s: f
    )
    assert (device["pci_id"], "type_known" in device) == ("0000:01:00.0", False)
    assert (
        hardware._vulkan_inference_device({**row, "type_known": False}, lambda f, _s: f)[
            "type_known"
        ]
        is False
    )
