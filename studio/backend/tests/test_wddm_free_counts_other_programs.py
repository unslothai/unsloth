# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
"""Under WDDM cuMemGetInfo misses other processes: the picture side has to read the whole card."""

import contextlib
import ctypes
import sys
import time
import types

import pytest
from own_thread_sleep import own_thread_sleep

torch = pytest.importorskip("torch")

from core.inference import diffusion_device
from core.inference import diffusion_memory as dm
from core.inference import flux3_prompt_upsampler as pup
from core.inference.media_plan import media_plan_scope
from utils.hardware import hardware as hw
from utils.hardware import nvidia as nv
from utils.paths import path_utils

MIB = 1024 * 1024
UUID = "5d3a0c1e-0000-1111-2222-333344445555"
TOTAL = 16_303
ALONE = 15_037
COVERED = 1_536  # of the plans' own 2 GiB reserve


class _Nvml:
    def __init__(self):
        self.free, self.total, self.reads, self.known = ALONE, TOTAL, 0, True

    def nvmlInit_v2(self):
        return 0

    def nvmlDeviceGetHandleByUUID(self, uuid, ref):
        ref._obj.value = 7
        return 0 if self.known and uuid == f"GPU-{UUID}".encode() else 6

    def nvmlDeviceGetMemoryInfo(self, handle, ref):
        assert handle.value == 7
        self.reads += 1
        ref._obj.total, ref._obj.free = self.total * MIB, self.free * MIB
        return 0


@pytest.fixture
def card(monkeypatch):
    """A 16 GB Windows card; ``cuda`` is this process's own reading, ``nvml`` the whole card's."""
    nvml = _Nvml()
    props = types.SimpleNamespace(uuid = UUID, total_memory = TOTAL * MIB, is_integrated = False)
    state = types.SimpleNamespace(nvml = nvml, props = props, cuda = ALONE)
    monkeypatch.delenv("UNSLOTH_WDDM_CUDA_COUNTS_OTHERS", raising = False)
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(ctypes, "CDLL", lambda *_a, **_k: nvml)
    monkeypatch.setattr(nv, "_nvml_cards", {}, raising = False)
    monkeypatch.setattr(hw, "IS_ROCM", False)
    monkeypatch.setattr(hw, "rocm_windows_free_is_untrusted", lambda: False)
    monkeypatch.setattr(hw, "rocm_linux_kernel_free_mib", lambda *_a, **_k: None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda *_a: props)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *_a: (state.cuda * MIB, TOTAL * MIB))
    monkeypatch.setattr(
        diffusion_device, "diffusion_device_scope", lambda _o: contextlib.nullcontext()
    )
    return state


def _free():
    free, total = hw.trusted_mem_get_info(0)
    assert total == TOTAL * MIB
    return free // MIB


def test_another_program_on_the_card_is_counted(card):
    card.nvml.free = 7_500
    assert _free() == 7_500 + COVERED
    assert hw.trusted_mem_get_info()[0] == (7_500 + COVERED) * MIB


def test_wsl_counts_it_and_plain_linux_does_not_ask(card, monkeypatch):
    card.nvml.free = 7_500
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(path_utils, "_is_wsl", lambda: False)
    assert (_free(), card.nvml.reads) == (ALONE, 0)
    monkeypatch.setattr(path_utils, "_is_wsl", lambda: True)
    assert _free() == 7_500 + COVERED


@pytest.mark.parametrize("gap, left", [(600, ALONE), (1_536, ALONE), (1_636, ALONE - 100)])
def test_a_browser_and_a_desktop_change_no_plan(card, gap, left):
    card.nvml.free = ALONE - gap
    assert _free() == left


def test_a_plan_keeps_the_covered_part_free():
    """A plan made with the reading ends below the whole card's free memory."""
    assert dm.discrete_reserve_mib(TOTAL) - COVERED >= 512


def test_a_higher_whole_card_reading_never_raises_it(card):
    card.nvml.free = ALONE + 600
    assert _free() == ALONE


def test_the_switch_restores_the_old_reading(card, monkeypatch):
    card.nvml.free = 7_500
    monkeypatch.setenv("UNSLOTH_WDDM_CUDA_COUNTS_OTHERS", "0")
    assert (_free(), card.nvml.reads) == (ALONE, 0)


@pytest.mark.parametrize(
    "case", ["shared memory", "other card", "unknown card", "no NVML", "Radeon"]
)
def test_an_unusable_whole_card_reading_changes_nothing(card, monkeypatch, case):
    card.nvml.free = 2_000
    if case == "shared memory":
        card.props.is_integrated = True
    elif case == "other card":
        card.nvml.total = 40_000
    elif case == "unknown card":
        card.nvml.known = False
    elif case == "Radeon":
        monkeypatch.setattr(hw, "IS_ROCM", True)
    else:

        def missing(*_a, **_k):
            raise OSError("nvml.dll")

        monkeypatch.setattr(ctypes, "CDLL", missing)
    assert _free() == ALONE


class _Helper(pup.PromptUpsamplerSidecar):
    unloaded = False

    def holds_vram(self):
        return not self.unloaded

    def unload(self, wait = True):
        self.unloaded = True


@pytest.mark.parametrize("left, released", [(1_006, True), (8_200, False)])
def test_the_prompt_helper_leaves_a_tight_card_before_the_picture(card, left, released):
    card.cuda = 8_537
    card.nvml.free = left
    helper = _Helper()
    assert helper.release_if_tight() is released
    assert helper.unloaded is released


def _settle(
    card,
    monkeypatch,
    steps = (),
):
    """Best reading and the waits of one settle; ``steps`` = (own, whole card) free after each wait."""
    slept, left = [], list(steps)

    def sleep(seconds):
        slept.append(seconds)
        if left:
            card.cuda, card.nvml.free = left.pop(0)

    monkeypatch.delenv("UNSLOTH_SETTLE_DELAY_S", raising = False)
    monkeypatch.setattr(time, "sleep", own_thread_sleep(sleep))
    target = types.SimpleNamespace(device = "cuda", backend = "cuda")
    return dm.settled_snapshot_device_memory(target).free_mib, slept


def test_a_program_that_stays_costs_one_short_read(card, monkeypatch):
    card.nvml.free = ALONE - 6_000
    assert _settle(card, monkeypatch) == (ALONE - 6_000 + COVERED, [0.25])


def test_a_program_that_is_leaving_is_waited_for(card, monkeypatch):
    card.nvml.free = ALONE - 6_000
    steps = [(ALONE, ALONE - 3_000), (ALONE, ALONE)]
    assert _settle(card, monkeypatch, steps) == (ALONE, [0.25, 1.0])
    card.nvml.free = ALONE - 6_000
    assert _settle(card, monkeypatch, [(ALONE, ALONE)]) == (ALONE, [0.25])


@pytest.mark.parametrize("staying_mib, waits", [(None, [0.25]), (6_000, [0.25]), (0, [1.0, 1.0])])
def test_a_plan_beside_another_program_does_not_open_the_card(
    card, monkeypatch, staying_mib, waits
):
    """None: WDDM. 0: on Linux a chat server that is just leaving, which keeps the full wait."""
    staying = None if staying_mib is None else staying_mib * MIB
    monkeypatch.setattr("utils.hardware.linux_staying_bytes", lambda _servers: staying)
    monkeypatch.setattr(torch.version, "hip", None, raising = False)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda *_a: 0)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *_a: pytest.fail("opened the card"))
    card.nvml.free = ALONE - 6_000
    with media_plan_scope():
        assert _settle(card, monkeypatch) == (ALONE - 6_000, waits)


def test_our_own_memory_still_coming_back_keeps_the_full_wait(card, monkeypatch):
    card.cuda, card.nvml.free = 9_000, 3_000
    steps = [(9_000, 3_000), (ALONE, ALONE - 6_000)]
    assert _settle(card, monkeypatch, steps) == (ALONE - 6_000 + COVERED, [1.0, 1.0])


def test_nobody_else_on_the_card_waits_for_nothing(card, monkeypatch):
    assert _settle(card, monkeypatch) == (ALONE, [])


def test_a_picture_is_refused_only_on_this_programs_own_reading(card):
    """Windows pages the other program out: slow, but it ran before the whole card was read."""
    card.nvml.free = 500
    memory = dm.snapshot_device_memory(types.SimpleNamespace(device = "cuda", backend = "cuda"))
    assert memory.free_mib == 500 + COVERED
    large = dict(width = 1152, height = 1152)
    assert dm.image_activation_verdict(device_memory = memory, **large).action == "refuse"
    assert dm.raise_on_image_activation_shortfall(device_memory = memory, **large).action == "run"
    card.cuda = 2_036
    with pytest.raises(dm.ImageActivationShortfallError):
        dm.raise_on_image_activation_shortfall(device_memory = memory, **large)


def test_what_is_kept_on_the_card_during_a_picture_leaves_room_for_other_programs(card):
    def free():
        return dm.cuda_mem_get_info_beside_others(0)[0] // MIB

    assert free() == ALONE
    card.nvml.free = ALONE - COVERED
    assert free() == ALONE
    card.nvml.free = 3_000
    assert free() == 3_000 + COVERED
    with media_plan_scope():
        assert free() == 3_000


@pytest.fixture
def h3i():
    """Imported before ``card`` stands in for Windows."""
    pytest.importorskip("diffusers")
    from core.inference import diffusion_minimax_h3_image

    return diffusion_minimax_h3_image


def test_minimax_h3_image_moves_to_ram_beside_other_programs_and_is_not_refused(
    h3i, card, monkeypatch
):
    monkeypatch.delenv(h3i.VRAM_BUDGET_ENV, raising = False)
    assert h3i.other_programs_gb("cuda:0") == 0
    card.nvml.free = 3_000
    others = h3i.other_programs_gb("cuda:0")
    assert others == pytest.approx((ALONE - 3_000 - COVERED) * MIB / 1e9)
    with media_plan_scope():
        assert h3i.other_programs_gb("cuda:0") == 0

    args = {"vram_gb": 48.0, "dit_gb": 21.0, "te_gb": 17.0}
    alone = h3i.plan_placement(host_gb = 200.0, **args)
    beside = h3i.plan_placement(host_gb = 200.0, others_gb = 30.0, **args)
    assert alone.placement != h3i.PLACE_STREAM and beside.placement == h3i.PLACE_STREAM
    # Too little RAM to stream: the load goes on as if it were alone, and Windows makes the room.
    tight = h3i.plan_placement(host_gb = 18.0, **args)
    assert h3i.plan_placement(host_gb = 18.0, others_gb = 30.0, **args).placement == tight.placement
    with pytest.raises(RuntimeError):
        h3i.plan_placement(host_gb = 18.0, **dict(args, vram_gb = 18.0))
