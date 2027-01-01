# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import contextlib
import sys
from types import SimpleNamespace

import pytest
import torch

from core.inference import diffusion_stable_arena as arena
from core.inference import host_pinning
from core.inference import rocm_bf16
from core.inference import video_stream_residency
from core.inference import windows_card_limit as W
from utils import hardware

from .test_diffusion_backend import (  # noqa: F401 - fixture
    _CountingPipe,
    _FakeOutOfMemoryError,
    _load_zimage_backend,
    fake_runtime,
)

MIB = 1 << 20
STATE = SimpleNamespace(device = "cuda", pipe = SimpleNamespace())


class _Card:
    def __init__(self, monkeypatch):
        self.total, self.others, self.used, self.cached = 16_303, 1_323, 6_922, 0
        self.fraction, self.emptied, self.spilled, self.blocks = 1.0, 0, 0, []
        monkeypatch.delenv(W.LIMIT_ENV, raising = False)
        monkeypatch.setattr(W, "_SHARE", {})
        monkeypatch.setattr(W, "_TOO_LARGE", {})
        monkeypatch.setattr(arena, "_MAPPED", {})
        monkeypatch.setattr(arena, "_PEAK_MAPPED", {})
        monkeypatch.setattr(rocm_bf16, "is_rocm_torch", lambda _torch: False)
        monkeypatch.setattr(host_pinning, "device_integrated_status", lambda _device = None: False)
        monkeypatch.setattr(video_stream_residency, "oversubscribing_host", lambda: True)
        monkeypatch.setattr(
            hardware,
            "trusted_mem_get_info",
            lambda index, covered_bytes: (self.free * MIB, self.total * MIB),
        )
        monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
        monkeypatch.setattr(torch.cuda, "empty_cache", self._empty)
        monkeypatch.setattr(
            torch.cuda, "memory_reserved", lambda index = None: (self.used + self.cached) * MIB
        )
        monkeypatch.setattr(
            torch.cuda,
            "get_device_properties",
            lambda index: SimpleNamespace(total_memory = self.total * MIB),
        )
        monkeypatch.setattr(torch.cuda, "set_per_process_memory_fraction", self._limit)

    @property
    def on_card(self):
        return self.others + self.used + self.cached + arena.mapped_bytes(0) // MIB

    @property
    def free(self):
        return max(0, self.total - self.on_card)

    def _limit(
        self,
        fraction,
        index = None,
    ):
        self.fraction = fraction

    def _empty(self):
        self.emptied += 1
        self.cached, self.blocks = 0, []

    def alloc(self, mib):
        if mib in self.blocks:
            self.blocks.remove(mib)
            self.cached -= mib
        elif self.used + self.cached + mib > self.fraction * self.total and self.fraction < 1:
            self._empty()
            if self.used + mib > self.fraction * self.total:
                raise torch.cuda.OutOfMemoryError("CUDA out of memory")
        self.used += mib
        self.spilled = max(self.spilled, self.on_card - self.total)

    def empty_all(self):
        self.cached, self.blocks, self.emptied, self.spilled = 0, [], 0, 0

    def give_back(self, mib):
        self.used -= mib
        self.cached += mib
        self.blocks.append(mib)


@pytest.fixture
def card(monkeypatch):
    return _Card(monkeypatch)


def _picture(card):
    for mib in (1_500, 2_000, 2_500, 3_000, 3_500):
        card.alloc(mib)
        card.give_back(mib)
        card.alloc(mib + 200)
        card.give_back(mib + 200)


def test_old_cache_is_returned_before_the_card_overflows(card):
    _picture(card)
    assert card.spilled > 3_000
    card.empty_all()
    assert W.hold(STATE) == (16_303 - 1_323 - 64) * MIB
    _picture(card)
    assert card.spilled == 0 and card.emptied


def test_a_card_that_overflowed_already_is_emptied_first(card):
    card.cached = 9_000
    W.hold(STATE)
    assert card.emptied == 1 and card.cached == 0
    assert card.fraction * card.total == pytest.approx(16_303 - 1_323 - 64, abs = 1)


def test_memory_that_other_programs_take_lowers_the_limit_of_the_next_picture(card):
    first = W.hold(STATE)
    card.others += 2_000
    assert W.hold(STATE) == first - 2_000 * MIB
    card.others -= 2_000
    assert W.hold(STATE) == first


def test_the_limit_counts_no_reserve_of_the_load_plans(monkeypatch):
    from utils.hardware import nvidia

    for name in ("rocm_linux_kernel_free_mib", "rocm_windows_free_is_untrusted"):
        monkeypatch.setattr(hardware.hardware, name, lambda *_a, **_k: None)
    monkeypatch.setattr(hardware.hardware, "IS_ROCM", False)
    monkeypatch.setattr(nvidia, "wddm_free_bytes", lambda _uuid, _total: 5_000 * MIB)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _index: (9_000 * MIB, 16_303 * MIB))
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _index: SimpleNamespace())
    assert hardware.trusted_mem_get_info(0)[0] == 6_536 * MIB
    assert hardware.trusted_mem_get_info(0, covered_bytes = 0)[0] == 5_000 * MIB


def test_the_limit_never_goes_below_what_pytorch_uses(card):
    card.used, card.others = 9_000, 9_000
    W.hold(STATE)
    assert card.fraction * card.total == pytest.approx(9_000, abs = 1)


def test_a_re_pin_range_counts_against_the_limit_and_comes_back_with_it(card):
    share = W.hold(STATE) // MIB
    arena._count_mapped(0, 3_479 * MIB)
    assert card.fraction * card.total == pytest.approx(share - 3_479, abs = 1)
    arena._count_mapped(0, -3_479 * MIB)
    assert card.fraction * card.total == pytest.approx(share, abs = 1)


def _range(monkeypatch, mib):
    class _Driver:
        created = 0

        def cuMemCreate(self, *_args):
            self.created += 1
            return 0

        def cuMemMap(self, *_args):
            return 0

        cuMemSetAccess = cuMemMap

    driver = _Driver()
    monkeypatch.setattr(arena, "_driver", lambda: driver)
    monkeypatch.setattr(torch.cuda, "device", lambda *_a, **_k: contextlib.nullcontext())
    monkeypatch.setattr(torch, "as_tensor", lambda *_a, **_k: "base")
    out = object.__new__(arena.VmmArena)
    out.__dict__.update(device_index = 0, device = "cuda:0", size = mib * MIB, va = 1 << 40)
    out.__dict__.update(_handle = None, _base = None, maps = 0, unmaps = 0, closed = False)
    monkeypatch.setattr(out, "_ensure_context", lambda: None)
    return out, driver


@pytest.mark.parametrize("limited", [True, False])
def test_weights_go_back_to_a_card_whose_old_cache_was_returned_first(card, monkeypatch, limited):
    if limited:
        W.hold(STATE)
    card.cached = 7_500
    encoder, driver = _range(monkeypatch, 3_479)
    assert encoder.map() == "base" and driver.created == 1
    assert card.emptied == limited
    assert (card.on_card > card.total) != limited


def test_weights_that_do_not_fit_the_card_stay_in_ram(card, monkeypatch):
    W.hold(STATE)
    card.used = 12_000
    encoder, driver = _range(monkeypatch, 3_479)
    with pytest.raises(RuntimeError, match = "cuMemCreate"):
        encoder.map()
    assert driver.created == 0 and not encoder.mapped and arena.mapped_bytes(0) == 0


def test_unloading_lifts_the_limit(card):
    W.hold(STATE)
    assert card.fraction < 1 and W.lift() and card.fraction == 1.0
    arena._count_mapped(0, 100 * MIB)
    assert card.fraction == 1.0 and not W.lift()


def test_the_whole_card_is_given_up_once(card):
    assert not W.give_up(STATE)
    W.hold(STATE)
    assert W.give_up(STATE) and card.fraction == 1.0 and not W.give_up(STATE)
    W.hold(STATE, None, "a smaller picture")
    assert card.fraction < 1


def test_a_picture_that_ran_out_is_not_tried_at_the_same_limit_again(card):
    large, small = (1472, 1632, True, 1), (1024, 1024, False, 0)
    W.hold(STATE, None, large)
    assert W.give_up(STATE, large)
    W.hold(STATE, None, small)
    assert card.fraction < 1
    assert W.hold(STATE, None, large) is None and card.fraction == 1.0
    card.others -= 300
    assert W.hold(STATE, None, large) and card.fraction < 1
    card.others += 300
    W.lift()
    assert W.hold(STATE, None, large) and card.fraction < 1


@pytest.mark.parametrize("case", ["linux", "off", "rocm", "integrated", "cpu"])
def test_elsewhere_nothing_is_limited(card, monkeypatch, case):
    state = STATE
    if case == "linux":
        monkeypatch.setattr(video_stream_residency, "oversubscribing_host", lambda: False)
    elif case == "off":
        monkeypatch.setenv(W.LIMIT_ENV, "0")
    elif case == "rocm":
        monkeypatch.setattr(rocm_bf16, "is_rocm_torch", lambda _torch: True)
    elif case == "integrated":
        monkeypatch.setattr(host_pinning, "device_integrated_status", lambda _device = None: True)
    else:
        state = SimpleNamespace(device = "cpu", pipe = None)
    assert W.hold(state) is None and card.fraction == 1.0 and not W.give_up(state)


def test_an_unreadable_card_renders_as_before(card, monkeypatch):
    def broken(_index):
        raise RuntimeError("no reading")

    monkeypatch.setattr(hardware, "trusted_mem_get_info", broken)
    assert W.hold(STATE) is None and card.fraction == 1.0


@pytest.mark.parametrize(
    "limited, family, share",
    [
        (True, "qwen-image-2.1", False),
        (False, "qwen-image-2.1", True),
        (True, "z-image", True),
        (True, None, True),
    ],
)
def test_the_text_encoder_of_qwen_image_21_keeps_no_share_of_a_limited_card(
    card, monkeypatch, limited, family, share
):
    from core.inference import diffusion_memory as dm

    monkeypatch.delenv(dm.TE_RESIDENT_ROOM_ENV, raising = False)
    monkeypatch.setattr(dm, "_free_reading_untrusted", lambda: False)
    if not limited:
        monkeypatch.setattr(video_stream_residency, "oversubscribing_host", lambda: False)
    memory = dm.DeviceMemory("cuda", "cuda", "discrete_vram", 14_980, 16_303)
    room = dm._resident_te_room_mib(memory, 8_917, 6_922, 2_000, 644, family)
    assert (room > 0) == share


class _FullCardPipe(_CountingPipe):
    def __init__(self, fails):
        super().__init__()
        self.fails, self.calls = fails, 0

    def __call__(self, **kwargs):
        self.calls += 1
        if self.calls <= self.fails:
            raise _FakeOutOfMemoryError("CUDA out of memory")
        return super().__call__(**kwargs)


@pytest.mark.parametrize("fails", [1, 2])
def test_a_picture_that_no_step_could_fit_is_made_with_system_memory(
    fake_runtime, tmp_path, monkeypatch, fails
):
    asked = []
    monkeypatch.setattr(
        W, "give_up", lambda state, picture: asked.append(picture) or len(asked) == 1
    )
    backend, pipe = _load_zimage_backend(tmp_path), _FullCardPipe(fails)
    object.__setattr__(backend._state, "pipe", pipe)
    monkeypatch.setattr(sys.modules["torch"].cuda, "empty_cache", lambda: None, raising = False)
    if fails == 1:
        assert backend.generate(prompt = "p", seed = 7)["seeds"] == [7]
    else:
        with pytest.raises(RuntimeError, match = "out of memory"):
            backend.generate(prompt = "p", seed = 7)
    assert pipe.calls == 2


def test_load_picture_and_unload_set_and_lift_it(fake_runtime, tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(W, "hold", lambda *_args: seen.append("hold"))
    monkeypatch.setattr(W, "lift", lambda index = None: seen.append("lift"))
    backend = _load_zimage_backend(tmp_path)
    assert "hold" in seen
    seen.clear()
    backend.generate(prompt = "p", seed = 7)
    assert seen == ["hold"]
    backend.unload()
    assert seen == ["hold", "lift"]


def test_a_large_source_image_does_not_name_a_small_one(fake_runtime, tmp_path, monkeypatch):
    import base64
    import io

    from PIL import Image

    def source(side):
        out = io.BytesIO()
        Image.new("RGB", (side, side)).save(out, "PNG")
        return base64.b64encode(out.getvalue()).decode()

    kinds = []
    backend = _load_zimage_backend(tmp_path)
    monkeypatch.setattr(W, "hold", lambda _state, _logger, kind = None: kinds.append(kind))
    for side in (1024, 512, 1024):
        backend.generate(prompt = "p", seed = 7, steps = 4, init_image = source(side))
    assert kinds[0] == kinds[2] != kinds[1]
