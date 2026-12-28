# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

_BACKEND = Path(__file__).resolve().parents[1]
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

torch = pytest.importorskip("torch")

from core.inference import diffusion_memory as dm  # noqa: E402
from core.inference import video_stream_residency as vsr  # noqa: E402
from utils.hardware import hardware as hw  # noqa: E402
from utils.hardware import nvidia  # noqa: E402

GIB = 1 << 30


@pytest.fixture
def card(monkeypatch):
    """A 32 GB card with 8 GiB of this process; CUDA says 24 GiB free, other programs hold 3 GiB of them."""
    state = types.SimpleNamespace(others = 3 * GIB, reserved = 8 * GIB)
    props = types.SimpleNamespace(uuid = "x", is_integrated = False, integrated = False)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _d = None: (24 * GIB, 32 * GIB))
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _d: props)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _d = None: state.reserved)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(hw, "IS_ROCM", False)
    monkeypatch.setattr(nvidia, "wddm_free_bytes", lambda _u, _t: 24 * GIB - state.others)
    return state


def test_a_clip_leaves_other_programs_their_memory(card):
    free, total, unused = vsr._physical_reading(torch, torch.device("cuda:0"), lambda _d: 2 * GIB)
    # as in the load's plan, which covers 1.5 GiB of them already
    assert (free, total, unused) == (int(22.5 * GIB), 32 * GIB, 2 * GIB)
    assert free == hw.trusted_mem_get_info(torch.device("cuda:0"))[0]


def test_other_programs_are_not_taken_for_cache_in_system_memory(card):
    card.reserved = 9 * GIB
    _free, _total, unused = vsr._physical_reading(torch, torch.device("cuda:0"), lambda _d: 2 * GIB)
    assert unused == GIB  # 1 GiB past the card, whatever the others hold


def test_every_reading_of_a_request_agrees(card):
    assert dm.cuda_mem_get_info(torch.device("cuda:0")) == (int(22.5 * GIB), 32 * GIB)


def test_a_card_of_our_own_reads_as_before(card):
    card.others = GIB
    assert vsr._physical_reading(torch, torch.device("cuda:0"), lambda _d: 0)[0] == 24 * GIB
    assert dm.cuda_mem_get_info(torch.device("cuda:0"))[0] == 24 * GIB
