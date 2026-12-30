# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Without PyTorch a MiniMax-H3 GGUF clip is planned with the NVIDIA card's memory, as it is with PyTorch."""

import threading
import time

import pytest

pytest.importorskip("av")

from core.inference import diffusion_device, diffusion_memory, sd_cpp_backend, video as v
from core.inference import video_minimax_h3 as h3, video_sd_cpp as native

from .test_video_sd_cpp_native import (  # noqa: F401
    NVIDIA,
    RADEON,
    WAN5B,
    _clip,
    _no_torch,
    engine,
    h3_on,
    served,
)


@pytest.fixture
def cards(monkeypatch):
    """(total GB, GB in use) of each NVIDIA card; the VRAM Budget keeps ``reserve`` of a card free."""
    options = frozenset({"--max-vram", "--stream-layers"})
    monkeypatch.setattr(sd_cpp_backend, "sd_cpp_graph_cut_options", lambda _binary: options)
    monkeypatch.setattr(h3, "h3_native_resident_bytes", lambda *_a: 34 << 30)

    def made_up(*rows, reserve = 0.0):
        found = [
            {"index": i, "visible_ordinal": i, "memory_total_gb": total, "vram_used_gb": used}
            for i, (total, used) in enumerate(rows)
        ]
        monkeypatch.setattr(h3, "_torchless_cards", h3._TorchlessCards())
        monkeypatch.setattr(diffusion_device, "torchless_cuda_cards", lambda: found)
        monkeypatch.setattr(diffusion_memory, "user_budget_reserve_share", lambda: reserve)
        monkeypatch.setattr(v, "_user_reserve_bytes", lambda _device, total: int(total * reserve))

    return made_up


def _engine_line(served):  # noqa: F811
    served.backend.generate(prompt = "x", width = 864, height = 480, num_frames = 124, steps = 1)
    return served.seen("start")[-1][1]


def _budget(line):
    return float(line[line.index("--max-vram") + 1])


def test_a_card_with_room_for_the_whole_model_keeps_it(cards, h3_on, served):  # noqa: F811
    cards((96.0, 1.0))
    h3_on("linux", NVIDIA)
    line = _engine_line(served)
    assert "--offload-to-cpu" not in line and 80 < _budget(line) < 95


@pytest.mark.parametrize("reserve, low, high", [(0.0, 5, 8), (0.25, 3, 6)])
def test_a_small_card_gets_a_limit_that_leaves_the_vram_budget(
    cards,
    h3_on,  # noqa: F811
    served,  # noqa: F811
    reserve,
    low,
    high,
):
    cards((8.0, 0.5), reserve = reserve)
    h3_on("linux", NVIDIA)
    line = _engine_line(served)
    assert "--offload-to-cpu" in line and low < _budget(line) < high


def test_an_idle_engine_gives_way_to_a_program_that_fills_the_card(cards):
    cards((24.0, 1.0))
    assert v._h3_native_server_pressure("cuda", None) is None
    cards((24.0, 23.9))
    assert "free VRAM" in v._h3_native_server_pressure("cuda", None)


def test_each_of_two_cards_is_read_by_its_own_number(cards):
    cards((12.0, 1.0), (24.0, 2.0))
    free = [v._h3_card_free_bytes("cuda", i) >> 30 for i in (0, 1)]
    assert free == [11, 22] and v._h3_visible_card_count("cuda") == 2
    # The engine chooses the card itself: no single reading is right.
    assert v._h3_card_free_bytes("cuda", None, single_card_only = True) is None


@pytest.mark.parametrize("rows", [((96.0, 1.0), (8.0, 0.5)), ((8.0, 0.5), (96.0, 1.0))])
def test_the_plan_for_two_cards_without_a_choice_reads_neither(cards, h3_on, served, rows):  # noqa: F811
    cards(*rows)
    h3_on("linux", NVIDIA, NVIDIA)
    line = _engine_line(served)
    assert "--offload-to-cpu" in line and _budget(line) == -1
    cards((24.0, 23.9), (24.0, 1.0))
    assert v._h3_native_server_pressure("cuda", None) is None
    assert "free VRAM" in v._h3_native_server_pressure("cuda", 0)


def test_an_nvidia_smi_that_hangs_is_asked_once_and_then_left_alone(cards, monkeypatch):
    cards()
    asked, release = [], threading.Event()
    monkeypatch.setattr(
        diffusion_device, "torchless_cuda_cards", lambda: asked.append(1) or release.wait(30)
    )
    monkeypatch.setattr(h3._TorchlessCards, "WAIT_S", 0.2)
    started = time.monotonic()
    try:
        for _ in range(5):
            assert v._h3_card_memory_bytes("cuda", None) == (None, None)
            h3._torchless_cards.forget()
    finally:
        release.set()
    assert len(asked) == 1 and time.monotonic() - started < 5


def test_one_reading_serves_a_clip_until_the_engine_ends(cards, monkeypatch):
    cards((48.0, 1.0))
    asked = []
    found = diffusion_device.torchless_cuda_cards()
    monkeypatch.setattr(diffusion_device, "torchless_cuda_cards", lambda: asked.append(1) or found)
    for _ in range(3):
        assert v._h3_card_free_bytes("cuda", None) >> 30 == 47
    assert len(asked) == 1
    h3._torchless_cards.forget()
    v._h3_card_free_bytes("cuda", None)
    assert len(asked) == 2


def test_another_video_model_that_fills_the_card_keeps_its_engine(cards, served, monkeypatch):  # noqa: F811
    cards((24.0, 23.0))
    monkeypatch.setattr(native, "host_device", lambda: "cuda")
    served.load(WAN5B)
    _clip(served)
    _clip(served, seed = 4)
    assert len(served.seen("start")) == 1


def test_the_default_files_fit_a_large_card(cards):
    cards((24.0, 0.0))
    assert h3._h3_gguf_fits_a_gpu() is False
    cards((12.0, 0.0), (48.0, 0.0))
    assert h3._h3_gguf_fits_a_gpu() is True


def test_a_radeon_is_planned_as_before(cards, h3_on, served):  # noqa: F811
    cards()
    assert h3_on("linux", RADEON)[0] == "vulkan"
    assert "-1" in _engine_line(served)
