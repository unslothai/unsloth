# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Two NVIDIA cards and no pick: an install without PyTorch takes the card that one with PyTorch takes."""

import asyncio
import sys
from types import SimpleNamespace

import pytest

import routes.inference as inf
from core.inference import diffusion_device, gpu_residency, torch_free, video_sd_cpp
from core.inference.diffusion_families import detect_family
from core.inference.llama_cpp import LlamaCppBackend
from utils.hardware import hardware as hw
from utils.hardware import nvidia

from .test_torchless_gguf_gpu_pin import _torchless_host

# name, GB, compute capability, (memory GB/s, units x GHz)
SMALL = ("NVIDIA GeForce RTX 3060", 12.0, (8, 6), (360.0, 50.0))
LARGE = ("NVIDIA GeForce RTX 4090", 24.0, (8, 9), (1008.0, 320.0))
OLD = ("NVIDIA GeForce GTX 1080 Ti", 11.0, (6, 1), (484.0, 44.0))
KLEIN = SimpleNamespace(
    model_path = "unsloth/FLUX.2-klein-4B-GGUF", gguf_filename = "flux-2-klein-4b-Q4_K_M.gguf"
)


@pytest.fixture
def pc(monkeypatch):
    def cards(
        *rows,
        torch,
        order = "PCI_BUS_ID",
    ):
        """rows: (card, GB in use)"""
        cards = [card for card, _used in rows]
        device = "cuda" if torch else "cpu"
        _torchless_host(monkeypatch, [card[:2] for card in cards], device = device)
        monkeypatch.setenv("CUDA_DEVICE_ORDER", order)
        monkeypatch.setattr(torch_free, "_torch_spec", lambda: object() if torch else None)
        if not torch:
            monkeypatch.setitem(sys.modules, "torch", None)
        monkeypatch.setattr(torch_free, "torch_absent", lambda: not torch)
        monkeypatch.setattr(video_sd_cpp, "host_device", lambda: "cuda")
        target = diffusion_device.DiffusionDeviceTarget(
            device, None, device, None, False, False, False
        )
        monkeypatch.setattr(
            diffusion_device, "resolve_diffusion_device_target", lambda **_k: target
        )
        monkeypatch.setattr(hw, "DEVICE", hw.DeviceType(device))
        monkeypatch.setattr(hw, "get_physical_gpu_count", lambda: len(rows))
        monkeypatch.setattr(hw, "_physical_gpu_count", len(rows))
        monkeypatch.setattr(hw, "_integrated_cuda_rows", lambda _ids: ({}, "index"))
        monkeypatch.setattr(
            nvidia,
            "get_visible_gpu_utilization",
            lambda ids, parent_cuda_visible_devices = None: {
                "available": True,
                "devices": [
                    {"index": i, "vram_total_gb": rows[i][0][1], "vram_used_gb": rows[i][1]}
                    for i in ids
                ],
            },
        )
        monkeypatch.setattr(
            nvidia, "get_compute_capabilities", lambda: {i: c[2] for i, c in enumerate(cards)}
        )
        monkeypatch.setattr(
            nvidia, "get_cuda_card_speeds", lambda **_k: {i: c[3] for i, c in enumerate(cards)}
        )
        monkeypatch.setattr(
            hw,
            "_cuda_cards_identical",
            lambda ids = None: len({cards[i] for i in ids or range(len(cards))}) == 1,
        )
        monkeypatch.setattr(diffusion_device, "_outgoing_vram_bytes", lambda: {})
        monkeypatch.setattr(diffusion_device, "_PINNED_AWAY_FROM_ZERO", False)
        monkeypatch.setattr(
            LlamaCppBackend,
            "_get_gpu_memory",
            staticmethod(
                lambda *_a, **_k: [
                    (i, int((c[1] - used) * 1024), int(c[1] * 1024))
                    for i, (c, used) in enumerate(rows)
                ]
            ),
        )

    return cards


def _card(request = KLEIN):
    async def ask():
        return await inf._selected_gpu_ordinal(
            None, request = request, fam = detect_family(request.model_path)
        )

    return asyncio.run(ask())


@pytest.mark.parametrize(
    "rows, card",
    [
        (((SMALL, 0.4), (LARGE, 0.6)), 1),  # both hold the model: the faster one
        (((LARGE, 0.6), (SMALL, 0.4)), 0),
        (((SMALL, 0.4), (LARGE, 22.0)), 0),  # a chat model fills the faster one
        (((SMALL, 11.0), (SMALL, 0.4)), 1),
        (((SMALL, 0.4), (SMALL, 0.4)), None),  # alike: the engine's own choice
        (((SMALL, 11.5), (OLD, 0.1)), 0),  # an older card is not taken for its room
        (((SMALL, 0.4),), None),
    ],
)
def test_the_card_is_the_one_an_install_with_torch_takes(pc, rows, card):
    pc(*rows, torch = True)
    with_torch = _card()
    pc(*rows, torch = False)
    assert _card() == with_torch == card


def test_a_card_is_named_by_its_nvidia_smi_row_whatever_order_cuda_counts_in(pc):
    pc((SMALL, 0.4), (LARGE, 0.6), torch = False, order = "FASTEST_FIRST")
    assert _card() == 1


def test_a_load_that_asks_later_gets_the_same_card(pc):
    pc((SMALL, 0.4), (LARGE, 0.6), torch = False)
    assert diffusion_device.auto_cuda_ranking_possible_cached() is None
    assert diffusion_device.auto_cuda_ordinal_for_load() == 1


def test_an_engine_that_does_not_draw_on_the_nvidia_cards_is_left_alone(pc, monkeypatch):
    pc((SMALL, 0.4), (LARGE, 0.6), torch = False)
    monkeypatch.setattr(video_sd_cpp, "host_device", lambda: "vulkan")
    assert _card() is None
    monkeypatch.setattr(gpu_residency, "_image_need", lambda *_a: (320, 7_000))
    assert gpu_residency.media_load_need_mib("diffusion", KLEIN, None) is None


def test_when_they_fit_prices_a_load_on_the_card_it_goes_to(pc, monkeypatch):
    pc((SMALL, 0.4), (LARGE, 0.6), torch = False)
    monkeypatch.setattr(gpu_residency, "_image_need", lambda *_a: (6_000, 3_000))
    rows, reason = gpu_residency._free_mib_by_gpu()
    assert reason is None and [rows[i]["total_mib"] for i in (0, 1)] == [12 * 1024, 24 * 1024]
    need = gpu_residency.media_load_need_mib("diffusion", KLEIN, _card())
    assert dict(need) == {1: 9_000}
    assert gpu_residency.can_load_alongside("diffusion", need)[0] is True


@pytest.mark.parametrize("used, card", [((1.6, 1.6), 0), ((18.0, 18.0), 0), ((18.0, 17.8), 1)])
def test_when_they_fit_prices_a_load_on_two_equal_cards(pc, monkeypatch, used, card):
    """A chat model spreads over both, so no card is picked: the engine takes the first, or the emptiest."""
    pc((LARGE, used[0]), (LARGE, used[1]), torch = False)
    monkeypatch.setattr(gpu_residency, "_image_need", lambda *_a: (320, 7_000))
    need = gpu_residency.media_load_need_mib("diffusion", KLEIN, None)
    assert dict(need) == {card: 7_320}
    assert gpu_residency.can_load_alongside("diffusion", need)[0] is (used[0] < 2)


def test_with_torch_a_load_without_a_card_stays_unpriced(pc, monkeypatch):
    pc((SMALL, 1.6), (SMALL, 1.6), torch = True)
    monkeypatch.setattr(gpu_residency, "_image_need", lambda *_a: (320, 7_000))
    assert gpu_residency.media_load_need_mib("diffusion", KLEIN, None) is None


def test_cards_the_engine_cannot_be_pinned_to_stay_unread(pc, monkeypatch):
    pc((SMALL, 0.4), (LARGE, 0.6), torch = False)
    monkeypatch.setattr(diffusion_device, "torchless_cuda_cards", lambda: [])
    assert gpu_residency._pool_without_torch() is None and _card() is None
