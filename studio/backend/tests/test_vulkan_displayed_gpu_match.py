# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Which Vulkan inference devices are the cards /api/system displays through CUDA or ROCm torch."""

from utils.hardware import hardware, nvidia
from utils.hardware import mark_displayed_vulkan_devices


def _vulkan(*devices):
    return {"backend": "vulkan", "devices": [dict(d) for d in devices]}


def _marks(info):
    return [d["is_displayed_gpu"] for d in info["devices"]]


def test_a_radv_driver_tag_still_names_the_rocm_card():
    rocm = {"backend": "rocm", "devices": [{"index": 0, "name": "AMD Radeon RX 7900 XTX"}]}
    info = _vulkan(
        {"index": 0, "name": "AMD Radeon RX 7900 XTX (RADV NAVI31)", "shared_memory": False},
        {"index": 1, "name": "AMD Radeon(TM) Graphics", "shared_memory": True},
    )
    mark_displayed_vulkan_devices(rocm, info)
    assert _marks(info) == [True, False]


def test_another_vendor_or_model_is_not_a_displayed_card():
    cuda = {"backend": "cuda", "devices": [{"index": 0, "name": "NVIDIA GeForce RTX 3090"}]}
    info = _vulkan(
        {"index": 0, "name": "NVIDIA GeForce RTX 3090", "shared_memory": False},
        {"index": 1, "name": "AMD Radeon RX 7900 XTX", "shared_memory": False},
        # Equality, not containment: an RX 7600 is not an RX 7600 XT.
        {"index": 2, "name": "NVIDIA GeForce RTX 3090 Ti", "shared_memory": False},
    )
    mark_displayed_vulkan_devices(cuda, info)
    assert _marks(info) == [True, False, False]


def test_more_same_named_vulkan_cards_than_displayed_ones_cannot_be_told():
    # A torch mask hides one of two identical cards; Vulkan lists both.
    rocm = {"backend": "rocm", "devices": [{"index": 0, "name": "AMD Radeon RX 7900 XTX"}]}
    info = _vulkan(
        {"index": 0, "name": "AMD Radeon RX 7900 XTX", "shared_memory": False},
        {"index": 1, "name": "AMD Radeon RX 7900 XTX", "shared_memory": False},
    )
    mark_displayed_vulkan_devices(rocm, info)
    assert _marks(info) == [None, None]


def test_a_masked_vulkan_list_cannot_prove_a_name_match(monkeypatch):
    # ROCm shows one Radeon, GGML_VK_VISIBLE_DEVICES shows Vulkan another of the same model.
    monkeypatch.setenv("GGML_VK_VISIBLE_DEVICES", "1")
    rocm = {"backend": "rocm", "devices": [{"index": 0, "name": "AMD Radeon RX 7900 XTX"}]}
    info = _vulkan(
        {"index": 0, "name": "AMD Radeon RX 7900 XTX", "shared_memory": False},
        {"index": 1, "name": "NVIDIA GeForce RTX 3090", "shared_memory": False},
    )
    mark_displayed_vulkan_devices(rocm, info)
    # A name no displayed card has still proves a mismatch.
    assert _marks(info) == [None, False]


def test_the_probe_ordinal_label_is_not_a_name():
    # The probe found no name and Studio labelled the device "Vulkan0": that proves nothing.
    cuda = {"backend": "cuda", "devices": [{"index": 0, "name": "NVIDIA GeForce RTX 3090"}]}
    info = _vulkan({"index": 0, "name": "Vulkan0", "shared_memory": False})
    mark_displayed_vulkan_devices(cuda, info)
    assert _marks(info) == [None]


def test_an_unnamed_vulkan_card_keeps_a_named_twin_from_matching():
    # Two RX 7900 XTX, torch shows one; the probe named only the second Vulkan card. Either may be
    # the displayed one, so neither is proven, and a model pinned to the second is not billed to it.
    rocm = {"backend": "rocm", "devices": [{"index": 0, "name": "AMD Radeon RX 7900 XTX"}]}
    info = _vulkan(
        {"index": 0, "name": "Vulkan0", "shared_memory": False},
        {"index": 1, "name": "AMD Radeon RX 7900 XTX", "shared_memory": False},
    )
    mark_displayed_vulkan_devices(rocm, info)
    assert _marks(info) == [None, None]
    # An iGPU is never a candidate, so it does not block a match.
    info = _vulkan(
        {"index": 0, "name": "Vulkan0", "shared_memory": True},
        {"index": 1, "name": "AMD Radeon RX 7900 XTX", "shared_memory": False},
    )
    mark_displayed_vulkan_devices(rocm, info)
    assert _marks(info) == [False, True]


def test_a_mismatch_needs_every_displayed_card_named():
    # A displayed card torch could not name may be the Vulkan card, whatever its name.
    rocm = {"backend": "rocm", "devices": [{"index": 0, "name": ""}]}
    info = _vulkan({"index": 0, "name": "AMD Radeon RX 7900 XTX", "shared_memory": False})
    mark_displayed_vulkan_devices(rocm, info)
    assert _marks(info) == [None]


def test_nvidia_matches_by_pci_bus_id_when_every_card_has_one(monkeypatch):
    monkeypatch.setattr(nvidia, "get_pci_bus_ids", lambda: {0: (0, "01:00.0"), 1: (0, "02:00.0")})
    cuda = {
        "backend": "cuda",
        "devices": [
            {"index": 0, "index_kind": "physical", "name": "NVIDIA GeForce RTX 3090"},
            {"index": 1, "index_kind": "physical", "name": "NVIDIA GeForce RTX 3090"},
        ],
    }
    # Two identical names, which names alone cannot pair; a third card on another bus.
    info = _vulkan(
        {
            "index": 0,
            "name": "NVIDIA GeForce RTX 3090",
            "shared_memory": False,
            "pci_id": "0000:02:00.0",
        },
        {
            "index": 1,
            "name": "NVIDIA GeForce RTX 3090",
            "shared_memory": False,
            "pci_id": "0000:01:00.0",
        },
        {
            "index": 2,
            "name": "NVIDIA GeForce RTX 3090",
            "shared_memory": False,
            "pci_id": "0000:03:00.0",
        },
    )
    mark_displayed_vulkan_devices(cuda, info)
    assert _marks(info) == [True, True, False]


def test_a_card_paired_by_bus_id_is_not_claimed_again_by_name(monkeypatch):
    monkeypatch.setattr(nvidia, "get_pci_bus_ids", lambda: {0: (0, "01:00.0")})
    cuda = {
        "backend": "cuda",
        "devices": [{"index": 0, "index_kind": "physical", "name": "NVIDIA GeForce RTX 3090"}],
    }
    # The first Vulkan 3090 is the displayed one by bus id; the second has no id to compare.
    info = _vulkan(
        {
            "index": 0,
            "name": "NVIDIA GeForce RTX 3090",
            "shared_memory": False,
            "pci_id": "0000:01:00.0",
        },
        {"index": 1, "name": "NVIDIA GeForce RTX 3090", "shared_memory": False},
    )
    mark_displayed_vulkan_devices(cuda, info)
    assert _marks(info) == [True, False]


def test_the_vulkan_inventory_carries_the_probe_pci_id():
    row = {
        "index": 0,
        "name": "X",
        "is_igpu": False,
        "free_mib": 1024,
        "total_mib": 2048,
        "pci_id": "0000:01:00.0",
    }
    assert (
        hardware._vulkan_inference_device(row, lambda free, _shared: free)["pci_id"]
        == "0000:01:00.0"
    )
