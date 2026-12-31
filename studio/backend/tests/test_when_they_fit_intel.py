# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""With PyTorch on one Intel GPU, a chat model and an image model stay loaded together when they fit (#28205)."""

import sys
from types import SimpleNamespace

import pytest

from core.inference import diffusion_engine_router, diffusion_memory, gpu_residency, torch_free
from core.inference.diffusion import DiffusionBackend
from core.inference.llama_cpp import LlamaCppBackend, _net_of_other_models_vram
from utils.hardware import hardware

from .test_one_model_at_a_time_without_torch import studio  # noqa: F401

MIB = 1024 * 1024
METEOR_LAKE, ARC_B580 = 0x7D55, 0xE20B
ARC, UHD = ("Intel(R) Arc(TM) B580 Graphics", False), ("Intel(R) UHD Graphics 770", True)
RADEON, NVIDIA = ("AMD Radeon RX 7800 XT", False), ("NVIDIA GeForce RTX 4070", False)
WEIGHTS = int(2048 * 1.05) + 6000


@pytest.fixture
def intel(studio, monkeypatch):  # noqa: F811
    """free: what the driver says; available: what Linux says."""

    def pc(
        device_id,
        *,
        free,
        total,
        available = 200_000,
        platform = "linux",
        wsl = False,
        cards = 1,
        chat_sees = None,
        vulkan = True,
    ):
        xpu = SimpleNamespace(
            is_available = lambda: True,
            device_count = lambda: cards,
            mem_get_info = lambda *_a: (free * MIB, total * MIB),
            get_device_properties = lambda *_a: SimpleNamespace(device_id = device_id),
        )
        studio.machine("linux-vulkan")
        studio.memory(free)
        studio.mode("fit")
        torch = SimpleNamespace(xpu = xpu, float16 = "float16", bfloat16 = "bfloat16")
        monkeypatch.setitem(sys.modules, "torch", torch)
        monkeypatch.setattr(torch_free, "torch_absent", lambda: False)
        monkeypatch.setattr(hardware, "DEVICE", hardware.DeviceType.XPU)
        monkeypatch.setattr(hardware, "get_parent_visible_gpu_ids", list)
        monkeypatch.setattr(
            diffusion_engine_router, "predict_engine", lambda *_a, **_k: "diffusers"
        )
        monkeypatch.setattr(
            DiffusionBackend,
            "_companion_cache_bytes",
            staticmethod(lambda *_a, **_k: 6000 * MIB),
        )
        for module in (gpu_residency, diffusion_memory):
            monkeypatch.setattr(
                module, "sys", SimpleNamespace(platform = platform, modules = sys.modules)
            )
        own = ("Intel(R) Graphics", True) if device_id == METEOR_LAKE else ARC
        rows = [
            {"index": i, "name": name, "is_igpu": igpu, "free_mib": free, "total_mib": total}
            for i, (name, igpu) in enumerate([own] if chat_sees is None else chat_sees)
        ]
        for name, answer in (
            ("_is_vulkan_backend", vulkan),
            ("_run_vulkan_probe", rows),
            ("_get_gpu_memory", [(r["index"], free, 0 if r["is_igpu"] else total) for r in rows]),
        ):
            monkeypatch.setattr(
                LlamaCppBackend, name, staticmethod(lambda *_a, answer = answer, **_k: answer)
            )
        monkeypatch.setattr(diffusion_memory, "_is_wsl2", lambda: wsl)
        monkeypatch.setattr(diffusion_memory, "_available_system_memory_mib", lambda: available)
        monkeypatch.setattr(diffusion_memory, "_cgroup_available_memory_mib", lambda: None)
        monkeypatch.setattr(diffusion_memory, "_cgroup_memory_limit_mib", lambda: None)
        return studio

    return pc


BOTH = {"chat", "image"}
LAPTOP = dict(device_id = METEOR_LAKE, free = 18_600, total = 59_600, available = 53_400)
CARD = dict(device_id = ARC_B580, free = 23_000, total = 24_000)


@pytest.mark.parametrize("first, second", [("chat", "image"), ("image", "chat")])
@pytest.mark.parametrize("mode", ["fit", "always"])
@pytest.mark.parametrize("pc", [LAPTOP, CARD, {**CARD, "platform": "win32"}])
def test_both_stay_loaded_when_they_fit(intel, pc, mode, first, second):
    studio = intel(**pc)
    studio.mode(mode)
    assert studio.load(first).status_code == 200
    answer = studio.load(second)
    assert answer.status_code == 200, answer.text
    assert studio.loaded() == BOTH and answer.json()["evicted"] == []


@pytest.mark.parametrize(
    "pc",
    [
        {**LAPTOP, "available": 16_000, "free": 6_000},
        {**CARD, "free": 11_000, "total": 12_000},
        # Windows and WSL do not say how much of the shared RAM is free.
        {**LAPTOP, "platform": "win32", "free": 53_400},
        {**LAPTOP, "wsl": True, "free": 53_400},
        {**CARD, "cards": 2},
        # The chat engine lists two such cards, or only another maker's.
        {**CARD, "chat_sees": [ARC, ARC]},
        {**CARD, "chat_sees": [NVIDIA], "vulkan": False},
        {**LAPTOP, "chat_sees": [NVIDIA]},
    ],
)
def test_the_chat_model_makes_room_when_they_do_not_fit(intel, pc):
    studio = intel(**pc)
    assert studio.load("chat").status_code == 200
    assert studio.load("image").status_code == 200
    assert studio.loaded() == {"image"}


def test_shared_ram_keeps_a_reserve_for_the_pc(intel):
    # The weights and 2 GiB beside a fifth of the RAM.
    enough = WEIGHTS + 2048 + int(59_600 * 0.2)
    need = {0: WEIGHTS + 1000}
    for available, fits in ((enough, True), (enough - 1, False)):
        intel(**{**LAPTOP, "free": 1_000, "available": available})
        price = gpu_residency.MediaNeed(need, weights_mib = WEIGHTS, headroom_mib = 1000, kind = "image")
        assert gpu_residency.can_load_alongside("diffusion", price)[0] is fits


@pytest.mark.parametrize("parent", [[], [0]])
@pytest.mark.parametrize("other", [UHD, RADEON])
def test_the_card_has_the_chat_engine_s_number(intel, monkeypatch, other, parent):
    studio = intel(**CARD, chat_sees = [other, ARC])
    monkeypatch.setattr(hardware, "get_parent_visible_gpu_ids", lambda: parent)
    assert studio.load("image").status_code == 200
    held, later = gpu_residency.media_held_mib(), gpu_residency.media_unallocated_mib()
    assert set(held) == set(later) == set(gpu_residency._free_mib_by_gpu()[0]) == {1}
    rows = [(0, 23_000, 24_000), (1, 23_000, 24_000)]
    left = _net_of_other_models_vram(rows, held, later)
    assert left[0] == rows[0] and left[1][1] < 23_000
    assert studio.load("chat").status_code == 200
    assert studio.loaded() == BOTH


@pytest.mark.parametrize("vulkan", [True, False])
def test_a_chat_engine_that_lists_no_card_still_keeps_both(intel, vulkan):
    studio = intel(**CARD, chat_sees = [], vulkan = vulkan)
    assert studio.load("chat").status_code == 200
    assert studio.load("image").status_code == 200
    assert studio.loaded() == BOTH
