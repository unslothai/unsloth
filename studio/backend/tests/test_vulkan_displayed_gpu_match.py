# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Which Vulkan inference devices are the cards /api/system displays through CUDA or ROCm torch."""

from utils.hardware import mark_displayed_vulkan_devices


def _marks(displayed_names, vulkan_devices, backend = "rocm"):
    gpu = {"backend": backend, "devices": [{"index": i, "name": n} for i, n in enumerate(displayed_names)]}
    info = {
        "backend": "vulkan",
        "devices": [{"index": i, "shared_memory": False, **d} for i, d in enumerate(vulkan_devices)],
    }
    mark_displayed_vulkan_devices(gpu, info)
    return [d["is_displayed_gpu"] for d in info["devices"]]


def test_the_same_card_through_two_apis_is_displayed():
    # The RADV driver tag and trademark marks do not hide the match.
    assert _marks(["AMD Radeon RX 7900 XTX"], [{"name": "AMD Radeon RX 7900 XTX (RADV NAVI31)"}]) == [True]


def test_another_model_or_an_igpu_is_not_a_displayed_card():
    # Equality, not containment: an RTX 3090 is not an RTX 3090 Ti.
    assert _marks(
        ["NVIDIA GeForce RTX 3090"],
        [
            {"name": "NVIDIA GeForce RTX 3090"},
            {"name": "NVIDIA GeForce RTX 3090 Ti"},
            {"name": "AMD Radeon(TM) Graphics", "shared_memory": True},
        ],
        backend = "cuda",
    ) == [True, False, False]


def test_a_name_that_cannot_single_out_one_card_proves_nothing(monkeypatch):
    # Two identical cards, torch shows one: either Vulkan card may be it.
    assert _marks(["AMD Radeon RX 7900 XTX"], [{"name": "AMD Radeon RX 7900 XTX"}] * 2) == [None, None]
    # A masked Vulkan list may hold another physical card of the same model.
    monkeypatch.setenv("GGML_VK_VISIBLE_DEVICES", "1")
    assert _marks(["AMD Radeon RX 7900 XTX"], [{"name": "AMD Radeon RX 7900 XTX"}]) == [None]


def test_without_a_real_name_on_every_card_nothing_is_proven():
    # The probe labels an unnamed device "Vulkan<i>": it could be the displayed card.
    assert _marks(
        ["AMD Radeon RX 7900 XTX"], [{"name": "Vulkan0"}, {"name": "AMD Radeon RX 7900 XTX"}]
    ) == [None, None]
    # A displayed card torch could not name may be any Vulkan card.
    assert _marks([""], [{"name": "AMD Radeon RX 7900 XTX"}]) == [None]
