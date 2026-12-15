# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
"""The streamed-DiT residency fit on a driver that backs an over-full card with shared system memory (Windows, WSL2).

Numbers are LTX-2.5 INT8 streamed on an RTX 5090 (32607 MiB, WSL2): before the third render the fit read free 0 and
11182 MiB of unused cache beside 16753 MiB resident and an 8956 MiB floor (36891 MiB reserved on the card), counted the
whole cache as room and kept 21583 MiB resident; that render took 606 s in shared memory.
"""

from __future__ import annotations

import sys
import types

import pytest

import core.inference.diffusion_memory as dm
import core.inference.video_stream_residency as vr

MIB = 1 << 20
TOTAL = 32607
FLOOR = 8956
RESIDENT = 16753
UNUSED = 11182
OTHERS = 1716  # the display and the encoder worker's context


def test_cache_past_the_card_is_not_room():
    reserved = FLOOR + RESIDENT + UNUSED
    assert reserved > TOTAL
    phys = vr.physical_unused_mib(
        free_mib = 0, total_mib = TOTAL, reserved_mib = reserved, unused_mib = UNUSED
    )
    assert phys == UNUSED - (reserved - TOTAL)
    # nothing spilled (native Linux, or a card with room): the whole cache counts, as before
    assert (
        vr.physical_unused_mib(free_mib = 4000, total_mib = TOTAL, reserved_mib = 20000, unused_mib = 3000)
        == 3000
    )


@pytest.fixture
def card(monkeypatch):
    torch = pytest.importorskip("torch")
    state = {"reserved": FLOOR + RESIDENT + UNUSED, "allocated": FLOOR + RESIDENT, "empties": 0}

    def free():
        return max(0, TOTAL - OTHERS - state["reserved"])

    def empty_cache():
        state["empties"] += 1
        state["reserved"] = state["allocated"]

    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device = None: (free() * MIB, TOTAL * MIB))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device = None: state["reserved"] * MIB)
    monkeypatch.setattr(
        torch.cuda, "memory_allocated", lambda device = None: state["allocated"] * MIB
    )
    monkeypatch.setattr(torch.cuda, "empty_cache", empty_cache)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(dm, "_graph_held_cache_bytes", lambda device = None: 0)
    monkeypatch.setattr(vr, "resident_mib", lambda module: RESIDENT)
    return state


def _fit_reading(monkeypatch):
    seen = {}

    def room(**kw):
        seen.update(kw)
        raise RuntimeError("stop after the reading")

    monkeypatch.setattr(vr, "room_mib", room)
    pipe = types.SimpleNamespace(transformer = types.SimpleNamespace())
    vr.fit_for_request(pipe, device = "cuda:0", floor_mib = FLOOR, width = 1280, height = 704, frames = 121)
    return seen


def test_a_spilled_cache_is_emptied_and_never_counted(card, monkeypatch):
    seen = _fit_reading(monkeypatch)
    assert card["empties"] == 1
    assert seen["unused_cache_mib"] == 0
    # what is left on the card beside the floor and the resident groups
    assert seen["free_mib"] == TOTAL - OTHERS - FLOOR - RESIDENT
    room = vr.measured_room_mib(
        free_mib = seen["free_mib"],
        unused_cache_mib = seen["unused_cache_mib"],
        resident_mib_now = RESIDENT,
        peak_extra_mib = 4599,
    )
    # the fit no longer grows the resident set past the card (it kept 21583 MiB on main)
    assert room < RESIDENT


def test_a_card_with_room_reads_as_before(card, monkeypatch):
    card["reserved"], card["allocated"] = 20000, 15000
    seen = _fit_reading(monkeypatch)
    assert card["empties"] == 0
    assert seen["unused_cache_mib"] == 5000
    assert seen["free_mib"] == TOTAL - OTHERS - 20000


def test_the_cap_is_the_share_less_headroom_never_below_the_reservation():
    assert vr.card_cap_mib(free_mib = 10007, reserved_mib = 20760, total_mib = TOTAL) == 30767 - 1024
    # spilled: the share is the card at most
    assert vr.card_cap_mib(free_mib = 0, reserved_mib = 36891, total_mib = TOTAL) == 36891
    assert vr.card_cap_mib(free_mib = 0, reserved_mib = 20000, total_mib = TOTAL) == 20000


@pytest.fixture
def capped(card, monkeypatch):
    torch = pytest.importorskip("torch")
    fractions = []
    monkeypatch.setattr(
        torch.cuda,
        "set_per_process_memory_fraction",
        lambda f, index = None: fractions.append((round(f, 4), index)),
    )
    monkeypatch.setattr(vr, "_CAPS", {})
    monkeypatch.delenv(vr.VIDEO_DIT_RESIDENT_CARD_CAP_ENV, raising = False)
    card["reserved"], card["allocated"] = 20760, 16506
    return fractions


@pytest.mark.parametrize("host", ["wsl", "windows"])
def test_an_oversubscribing_host_caps_the_allocator_at_the_card(capped, monkeypatch, host):
    if host == "wsl":
        monkeypatch.setattr(sys, "platform", "linux")
        monkeypatch.setenv("WSL_DISTRO_NAME", "Ubuntu-26.04")
    else:
        monkeypatch.setattr(sys, "platform", "win32")
    seen = _fit_reading(monkeypatch)
    free = TOTAL - OTHERS - 20760
    cap = free + 20760 - vr.CARD_CAP_HEADROOM_MIB
    assert capped == [(round(cap / TOTAL, 4), 0)]
    # the room is read inside the cap
    assert seen["free_mib"] == free - vr.CARD_CAP_HEADROOM_MIB
    vr.release_card_cap()
    assert capped[-1] == (1.0, 0)
    assert vr._CAPS == {}


def test_native_linux_and_the_kill_switch_stay_uncapped(capped, monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.delenv("WSL_DISTRO_NAME", raising = False)
    monkeypatch.delenv("WSL_INTEROP", raising = False)
    monkeypatch.setattr(vr.os, "uname", lambda: types.SimpleNamespace(release = "6.8.0-generic"))
    seen = _fit_reading(monkeypatch)
    assert capped == [] and seen["free_mib"] == TOTAL - OTHERS - 20760
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setenv(vr.VIDEO_DIT_RESIDENT_CARD_CAP_ENV, "0")
    _fit_reading(monkeypatch)
    assert capped == []


def test_unloading_the_video_load_lifts_the_cap(capped, monkeypatch):
    from core.inference import video

    vr._CAPS[0] = 29000
    video._release_video_expandable()
    assert capped[-1] == (1.0, 0) and vr._CAPS == {}
