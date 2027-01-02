# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import contextlib
import sys
import threading
from types import SimpleNamespace

import pytest
import torch

from core.inference import host_pinning
from core.inference import rocm_bf16
from core.inference import rocm_card_room as R
from core.inference import video_ltx2_vae_tiles
from core.inference import video_stream_residency
from utils import hardware

from .test_diffusion_backend import (  # noqa: F401 - fixture
    _CountingPipe,
    _FakeOutOfMemoryError,
    _load_zimage_backend,
    fake_runtime,
)
from .test_video_backend import _load_gguf
from .test_video_backend import fake_runtime as video_runtime  # noqa: F401 - fixture


MIB = 1 << 20


class _Card:
    """PyTorch holds used + cached MiB; everything else on the card is native."""

    def __init__(self, monkeypatch):
        self.total, self.used, self.cached, self.native = 32_624, 24_000, 0, 300
        self.fraction, self.emptied, self.late_s = 1.0, 0, 0.014
        monkeypatch.delenv(R.ROOM_ENV, raising = False)
        monkeypatch.setattr(R, "_LIMITED", {})
        monkeypatch.setattr(R, "_OUTSIDE", {})
        monkeypatch.setattr(R, "_THREAD", threading.local())
        monkeypatch.setattr(rocm_bf16, "_device_gfx_arch", lambda _torch, _index: self.arch)
        self.arch = "gfx1200"
        self.made = []  # [data type, limit]
        monkeypatch.setattr(
            torch, "ones", lambda _shape, device, dtype: SimpleNamespace(dtype = dtype, device = device)
        )
        monkeypatch.setattr(torch, "mm", lambda a, _b: self.made.append((a.dtype, self.fraction)))
        self.late, self.now = (
            [],
            0.0,
        )  # memory given back that the driver still counts: [MiB, until]
        clock = SimpleNamespace(monotonic = lambda: self.now, sleep = self._sleep)
        monkeypatch.setattr(R, "time", clock)
        monkeypatch.setattr(rocm_bf16, "is_rocm_torch", lambda _torch: True)
        monkeypatch.setattr(host_pinning, "device_integrated_status", lambda _device = None: False)
        monkeypatch.setattr(video_stream_residency, "oversubscribing_host", lambda: False)
        monkeypatch.setattr(
            hardware, "trusted_mem_get_info", lambda index: (self.free * MIB, self.total * MIB)
        )
        monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
        monkeypatch.setattr(torch.cuda, "empty_cache", self._empty)
        monkeypatch.setattr(
            torch.cuda, "memory_reserved", lambda index = None: (self.used + self.cached) * MIB
        )
        monkeypatch.setattr(
            torch.cuda,
            "get_per_process_memory_fraction",
            lambda index: self.fraction,
            raising = False,
        )
        monkeypatch.setattr(
            torch.cuda,
            "set_per_process_memory_fraction",
            lambda fraction, index: setattr(self, "fraction", fraction),
        )

    @property
    def free(self):
        late = sum(mib for mib, until in self.late if self.now < until)
        return self.total - self.used - self.cached - self.native - late

    def _sleep(self, seconds):
        self.now += seconds

    def _empty(self):
        self.emptied += 1
        self.give_back(self.cached)

    def give_back(self, mib):
        self.cached -= mib
        self.late.append((mib, self.now + self.late_s))

    def fill(self):
        self.now += 1.0
        limit = min(round(self.fraction * self.total), self.total - self.native)
        self.cached = max(self.cached, limit - self.used)


@pytest.fixture
def card(monkeypatch):
    return _Card(monkeypatch)


@pytest.mark.parametrize("room", [R.NEW_KERNELS_MIB, 256])
def test_the_room_stays_free_while_the_cache_grows(card, room):
    card.fill()
    assert card.free == 0
    for _ in range(3):
        with R.card_room("cuda", room):
            card.fill()
            assert abs(card.free - room) <= 1
        assert card.fraction == 1.0


@pytest.mark.parametrize("known", [False, True])
@pytest.mark.parametrize("before", [False, True])
def test_memory_the_driver_reports_late_does_not_lower_the_limit(card, known, before):
    """R9700: freed memory counts as used for some ms, so a limit read then is too low."""
    if known:
        with R.card_room("cuda"):
            pass
    card.used, card.cached = 22_000, 8_020
    if before:  # given back just before this render, else by the limit's own empty_cache
        card.give_back(8_020)
    else:
        card.fill()
    with R.card_room("cuda"):
        assert abs(card.fraction * card.total - (card.total - card.native - R.NEW_KERNELS_MIB)) <= 1


@pytest.mark.parametrize("clip", [True, False])
@pytest.mark.parametrize("late", [0.014, 0.6])
def test_a_clip_starts_when_the_driver_has_the_cache_back(card, late, clip):
    card.late_s = late
    state = SimpleNamespace(device = "cuda", pipe = SimpleNamespace())
    for render in range(R._FIRST_RENDERS):
        start = card.now
        with R.render_room(state, clip = clip):
            assert card.emptied == render
            if clip:
                assert card.free == card.total - card.used - card.cached - card.native
            if render:  # the first one reads what is outside PyTorch
                assert card.now - start <= (late + 0.02 if clip else 0)
            card.native += 60
            card.fill()


def test_a_card_that_stays_full_holds_a_clip_up_once(card):
    card.late_s = 60.0
    card.fill()
    start = card.now
    with R.card_room("cuda", clip = True):
        assert card.now - start <= R._SETTLE_S + R._GIVEN_BACK_S + 0.02
    start = card.now
    with R.card_room("cuda", clip = True):
        assert card.emptied == 2 and card.now == start


def test_only_a_jump_is_read_again(card):
    with R.card_room("cuda"):
        pass
    start = card.now
    card.native += 100  # kernels that a picture loaded
    with R.card_room("cuda"):
        assert card.now == start
    card.native += 2_000  # another program: believed after the wait, and then known
    with R.card_room("cuda"):
        assert round(card.fraction * card.total) == card.total - card.native - R.NEW_KERNELS_MIB
        assert start < card.now <= start + R._SETTLE_S + 0.01
    start = card.now
    with R.card_room("cuda"):
        assert card.now == start


def test_a_render_that_needs_the_whole_card_gets_it_once(card):
    with R.card_room("cuda"):
        assert R.give_up("cuda:0") and card.fraction == 1.0
        assert not R.give_up("cuda")
    assert not R.give_up("cuda") and card.fraction == 1.0
    with R.card_room("cuda"):
        assert card.fraction < 1.0


def test_a_card_that_other_programs_fill_keeps_what_pytorch_holds(card):
    card.native = card.total - card.used - 100
    with R.card_room("cuda"):
        assert round(card.fraction * card.total) == card.used


def test_two_renders_at_once_lift_the_limit_after_the_last(card):
    with R.card_room("cuda"):
        with R.card_room("cuda"):
            pass
        assert card.fraction < 1.0
    assert card.fraction == 1.0


def test_a_limit_set_elsewhere_stays(card):
    card.fraction = 0.5
    with R.card_room("cuda"):
        assert card.fraction == 0.5 and not R.give_up("cuda")
    assert card.fraction == 0.5


def test_a_failed_render_lifts_the_limit(card):
    with pytest.raises(ValueError):
        with R.card_room("cuda"):
            raise ValueError
    assert card.fraction == 1.0


def test_an_error_here_never_reaches_the_render(card, monkeypatch):
    def fail(index):
        raise RuntimeError("unreadable")

    monkeypatch.setattr(hardware, "trusted_mem_get_info", fail)
    with R.card_room("cuda"):
        pass
    assert card.fraction == 1.0


@pytest.mark.parametrize(
    "case", ["nvidia", "integrated", "unknown", "windows", "cpu", "off", "none"]
)
def test_other_devices_render_as_before(card, monkeypatch, case):
    if case == "nvidia":
        monkeypatch.setattr(rocm_bf16, "is_rocm_torch", lambda _torch: False)
    if case in ("integrated", "unknown"):
        status = True if case == "integrated" else None
        monkeypatch.setattr(host_pinning, "device_integrated_status", lambda _device = None: status)
    if case == "windows":
        monkeypatch.setattr(video_stream_residency, "oversubscribing_host", lambda: True)
    if case == "off":
        monkeypatch.setenv(R.ROOM_ENV, "0")
    device, pipe = {"cpu": "cpu", "none": None}.get(case, "cuda"), SimpleNamespace()
    with R.card_room(device):
        assert card.fraction == 1.0 and not R.give_up("cuda")
    with R.render_room(SimpleNamespace(device = device, pipe = pipe)):
        assert card.fraction == 1.0 and not vars(pipe)
    assert not card.emptied


def _limited(
    card,
    state,
    loras = None,
    error = None,
):
    with contextlib.suppress(ValueError), R.render_room(state, loras):
        limited = card.fraction < 1.0
        if error:
            raise error
    assert card.fraction == 1.0
    return limited


def test_only_a_loads_first_renders_leave_room(card):
    state = SimpleNamespace(device = "cuda", pipe = SimpleNamespace())
    assert _limited(card, state, error = ValueError("stopped"))  # does not count
    assert [_limited(card, state) for _ in range(6)] == [True] * R._FIRST_RENDERS + [False] * 2
    assert _limited(card, SimpleNamespace(device = "cuda", pipe = SimpleNamespace()))  # the next load
    assert _limited(card, SimpleNamespace(device = "cuda"))  # nowhere to count: as if first


def test_a_load_that_needed_the_whole_card_is_not_limited_again(card):
    state = SimpleNamespace(device = "cuda", pipe = SimpleNamespace())
    with pytest.raises(ValueError), R.render_room(state):
        assert R.give_up("cuda")
        raise ValueError
    assert not _limited(card, state) and not _limited(card, state, [("a.safetensors", 1.0)])


def test_the_first_clip_with_a_swapped_lora_leaves_room(card):
    pipe = SimpleNamespace()
    state = SimpleNamespace(device = "cuda", pipe = pipe)
    R.new_kernels_ahead(pipe)
    assert [_limited(card, state) for _ in range(5)] == [True] * 4 + [False]
    R.new_kernels_ahead(pipe)
    assert [_limited(card, state) for _ in range(3)] == [True, False, False]


def test_each_thread_makes_its_library_handles_while_the_card_has_room(card):
    """rocBLAS asked for 25 MiB in the second picture; a full card did not have them, and the server ended."""
    state = SimpleNamespace(device = "cuda", pipe = SimpleNamespace())
    for _ in range(R._FIRST_RENDERS + 2):
        _limited(card, state)
    assert [dtype for dtype, _ in card.made] == [torch.bfloat16, torch.float64]
    assert not _limited(card, state)
    card.fill()
    worker = threading.Thread(target = lambda: _limited(card, state))
    worker.start()
    worker.join()
    assert len(card.made) == 4 and all(limit < 1.0 for _, limit in card.made)
    assert card.emptied and card.fraction == 1.0


@pytest.mark.parametrize(
    "case", ["gfx1100", "gfx1101", "gfx1102", "gfx1030", "", "nvidia", "integrated", "windows"]
)
def test_only_rx_9000_cards_make_handles_early(card, monkeypatch, case):
    if case == "nvidia":
        monkeypatch.setattr(rocm_bf16, "is_rocm_torch", lambda _torch: False)
    elif case == "integrated":
        monkeypatch.setattr(host_pinning, "device_integrated_status", lambda _device = None: True)
    elif case == "windows":
        monkeypatch.setattr(video_stream_residency, "oversubscribing_host", lambda: True)
    else:
        card.arch = case
    with R.render_room(SimpleNamespace(device = "cuda", pipe = SimpleNamespace())):
        assert not card.made
    assert card.fraction == 1.0


def test_a_handle_that_cannot_be_made_never_stops_a_render(card, monkeypatch):
    def fail(*_args):
        raise RuntimeError("out of memory")

    monkeypatch.setattr(torch, "mm", fail)
    state = SimpleNamespace(device = "cuda", pipe = SimpleNamespace())
    assert _limited(card, state)


def _kept_layers(monkeypatch, layers):
    from core.inference import diffusion_memory

    left, asked = [layers], []

    def release(
        pipe,
        need_mib,
        logger = None,
        **_kwargs,
    ):
        asked.append(need_mib)
        left[0] = max(0, left[0] - -(-need_mib // 900))

    monkeypatch.setattr(diffusion_memory, "resident_group_mib", lambda _pipe: 900 * left[0])
    monkeypatch.setattr(diffusion_memory, "release_resident_groups", release)
    return left, asked


def test_layers_stream_only_after_the_whole_card_was_not_enough(card, monkeypatch):
    left, _ = _kept_layers(monkeypatch, 3)
    state = SimpleNamespace(device = "cuda", pipe = SimpleNamespace())
    with R.render_room(state):
        assert not R.stream_more(state, 768) and left == [3]
        assert R.give_up("cuda") and R.stream_more(state, 768) and left == [2]
    with R.render_room(state):
        assert R.stream_more(state, 768) and left == [1]
        assert R.stream_more(state, 768) and left == [0] and not R.stream_more(state, 768)


def test_layers_stream_in_a_later_picture_that_had_no_limit(card, monkeypatch):
    left, _ = _kept_layers(monkeypatch, 2)
    state = SimpleNamespace(device = "cuda", pipe = SimpleNamespace())
    for _ in range(R._FIRST_RENDERS):
        _limited(card, state)
    with R.render_room(state):
        assert card.fraction == 1.0 and R.stream_more(state, 768) and left == [1]


def test_a_decode_or_another_card_does_not_stream_layers(card, monkeypatch):
    left, _ = _kept_layers(monkeypatch, 2)
    state = _second_clip(card)
    with R.render_room(state):
        assert R.lift_for_decode(state) and not R.stream_more(state, 768)
    monkeypatch.setattr(rocm_bf16, "is_rocm_torch", lambda _torch: False)
    assert not R.stream_more(state, 768) and left == [2]


def test_a_pass_inside_a_picture_does_not_use_up_the_first_renders(card):
    state = SimpleNamespace(device = "cuda", pipe = SimpleNamespace())
    for _ in range(R._FIRST_RENDERS + 1):
        with R.render_room(state, counts = False):
            assert card.fraction < 1.0
    assert _limited(card, state)


@pytest.mark.parametrize("ordinals", [{"placed_ordinal": 1}, {"gpu_ordinal": 1}])
def test_the_models_card_is_limited_not_the_threads(card, ordinals):
    state = SimpleNamespace(device = "cuda", pipe = SimpleNamespace(), **ordinals)
    with R.render_room(state):
        assert list(R._LIMITED) == [1]
    with R.card_room(1):  # the background compile's samples carry a bare index
        assert list(R._LIMITED) == [1]


def test_the_first_render_with_other_loras_leaves_room(card):
    state = SimpleNamespace(device = "cuda", pipe = SimpleNamespace())
    for _ in range(R._FIRST_RENDERS):
        _limited(card, state)
    a, b = ("a.safetensors", 1.0), ("b.safetensors", 0.5)
    asked = [[a], [a], [("a.safetensors", 0.3)], [a, b], [a, b], None, []]
    assert [_limited(card, state, loras) for loras in asked] == [
        True,
        False,
        False,
        True,
        False,
        True,
        False,
    ]


def _second_clip(card, **where):
    state = SimpleNamespace(device = "cuda", pipe = SimpleNamespace(), **where)
    assert _limited(card, state)
    return state


def test_a_clips_decode_gets_the_whole_card_from_the_second_one_on(card):
    state = SimpleNamespace(device = "cuda", pipe = SimpleNamespace())
    assert not R.lift_for_decode(state)
    assert _limited(card, state, error = ValueError("stopped"))
    with R.render_room(state):
        assert not R.lift_for_decode(state) and card.fraction < 1.0
        assert R.give_up("cuda:0")
    state = _second_clip(card)
    for _ in range(1, R._FIRST_RENDERS):
        with R.render_room(state):
            assert card.fraction < 1.0
            assert R.lift_for_decode(state)
            card.fill()
            assert card.free == 0
            assert not R.lift_for_decode(state)  # the sound's decoder
        assert card.fraction == 1.0 and not R._LIMITED
    with R.render_room(state):
        assert card.fraction == 1.0 and not R.lift_for_decode(state)


def _start_16gb(card, native = 241):
    card.total, card.used, card.cached, card.native = 16_304, 7_192, 694, native
    return SimpleNamespace(device = "cuda", pipe = SimpleNamespace())


@pytest.mark.parametrize("desktop", [0, 300])
def test_the_first_clips_decode_leaves_room_after_its_own_kernels(card, desktop):
    """1,022 MiB arriving before the first decode once filled the card and ended the server."""
    state = _start_16gb(card, 241 + desktop)
    with R.render_room(state, clip = True):
        assert round(card.fraction * card.total) == 15_295 - desktop
        card.native += 1_022
        assert not R.lift_for_decode(state)
        card.fill()
        assert abs(card.free - R.DECODE_ROOM_MIB) <= 1
        # LTX-2.5's largest request there; refused, its decode takes minutes
        assert desktop or card.fraction * card.total >= 14_753
        assert (
            R.give_up("cuda") and card.fraction == 1.0
        )  # the slower routes still get the whole card
    assert card.fraction == 1.0 and not R._LIMITED


def test_the_first_clips_decode_never_raises_the_limit(card):
    state = _start_16gb(card)
    with R.render_room(state, clip = True):
        limit = card.fraction
        card.native += 500  # the room is not used up
        assert not R.lift_for_decode(state) and card.fraction == limit
        card.native -= 400
        assert not R.lift_for_decode(state) and card.fraction == limit


def test_memory_given_back_before_the_first_decode_does_not_lower_the_limit(card):
    card.late_s = 0.6
    state = _start_16gb(card)
    with R.render_room(state, clip = True):
        card.fill()
        card.native += 1_022
        card._empty()
        assert not R.lift_for_decode(state)
        assert round(card.fraction * card.total) == card.total - card.native - R.DECODE_ROOM_MIB


def test_a_first_clip_whose_card_cannot_be_read_keeps_its_limit(card, monkeypatch):
    state = _start_16gb(card)

    def fail(index):
        raise RuntimeError("unreadable")

    with R.render_room(state, clip = True):
        limit = card.fraction
        monkeypatch.setattr(hardware, "trusted_mem_get_info", fail)
        with pytest.raises(RuntimeError):  # the clip logs it and decodes under the limit
            R.lift_for_decode(state)
        assert card.fraction == limit
    assert card.fraction == 1.0 and not R._LIMITED


def test_the_next_clip_of_a_full_16gb_card_still_gets_the_whole_card(card):
    state = _start_16gb(card)
    with R.render_room(state, clip = True):
        card.native += 1_022
        R.lift_for_decode(state)
    with R.render_room(state, clip = True):
        assert R.lift_for_decode(state) and card.fraction == 1.0


def test_a_decode_that_runs_out_on_the_whole_card_takes_the_slower_routes(card):
    state = _second_clip(card)
    with R.render_room(state):
        assert R.lift_for_decode(state) and not R.give_up("cuda:0")
    assert _limited(card, state)


def test_a_clip_that_needed_the_whole_card_before_its_decode_is_not_limited_again(card):
    state = _second_clip(card)
    with R.render_room(state):
        assert R.give_up("cuda") and not R.lift_for_decode(state)
    assert not _limited(card, state)


def test_the_decode_lifts_the_limit_of_the_models_card_only(card):
    state = _second_clip(card, placed_ordinal = 1)
    with R.card_room("cuda:0"):
        assert not R.lift_for_decode(state) and card.fraction < 1.0
    with R.render_room(state):
        assert R.lift_for_decode(state) and card.fraction == 1.0


class _FullCardPipe(_CountingPipe):
    def __init__(self, failures):
        super().__init__()
        self.failures, self.seeds = failures, []

    def __call__(self, **kwargs):
        generator = kwargs["generator"]
        rows = generator if isinstance(generator, list) else [generator]
        self.seeds.append([row.manual for row in rows])
        if len(self.seeds) <= self.failures:
            raise _FakeOutOfMemoryError("CUDA out of memory")
        return super().__call__(**kwargs)


@pytest.mark.parametrize("seeds", [[7], [1, 2, 3, 4]])
def test_a_picture_that_ran_out_is_rendered_once_more_at_its_size(
    fake_runtime, tmp_path, monkeypatch, seeds
):
    asked = []
    monkeypatch.setattr(R, "give_up", lambda device: asked.append(device) or len(asked) == 1)
    backend, pipe = _load_zimage_backend(tmp_path), _FullCardPipe(1)
    object.__setattr__(backend._state, "pipe", pipe)
    emptied = []
    monkeypatch.setattr(
        sys.modules["torch"].cuda,
        "empty_cache",
        lambda: emptied.append(len(pipe.seeds)),
        raising = False,
    )
    out = backend.generate(prompt = "p", seeds = seeds)
    assert out["seeds"] == seeds and pipe.seeds == [seeds, seeds]
    assert 1 in emptied


def _streaming_backend(
    tmp_path,
    monkeypatch,
    failures,
    whole = True,
):
    asked = []
    monkeypatch.setattr(
        R, "give_up", lambda device: whole and not asked and not asked.append("card")
    )
    backend, pipe = _load_zimage_backend(tmp_path), _FullCardPipe(failures)
    object.__setattr__(backend._state, "pipe", pipe)
    monkeypatch.setattr(
        R, "stream_more", lambda state, mib, logger = None: asked.append(mib) or len(asked) < 9
    )
    return backend, pipe, asked


def test_a_picture_takes_the_whole_card_before_it_streams_layers(
    fake_runtime, tmp_path, monkeypatch
):
    backend, pipe, asked = _streaming_backend(tmp_path, monkeypatch, 4)
    assert backend.generate(prompt = "p", seed = 7)["seeds"] == [7]
    assert asked == ["card", 768, 1536, 3072] and pipe.seeds == [[7]] * 5


def test_a_batch_is_split_before_layers_stream(fake_runtime, tmp_path, monkeypatch):
    backend, pipe, asked = _streaming_backend(tmp_path, monkeypatch, 1, whole = False)
    assert backend.generate(prompt = "p", seeds = [1, 2])["seeds"] == [1, 2]
    assert not asked and pipe.seeds == [[1, 2], [1], [2]]


def test_a_timing_run_does_not_stream_layers(fake_runtime, tmp_path, monkeypatch):
    from core.inference import diffusion as D

    backend, _pipe, asked = _streaming_backend(tmp_path, monkeypatch, 9, whole = False)
    monkeypatch.setattr(D.batch_idle_race, "racing", lambda: True)
    with pytest.raises(RuntimeError, match = "out of memory"):
        backend.generate(prompt = "p", seed = 7)
    assert not asked


def test_the_work_after_a_load_leaves_the_limit_for_the_first_picture(
    fake_runtime, tmp_path, monkeypatch
):
    from core.inference import diffusion as D

    backend, pipe, asked = _streaming_backend(tmp_path, monkeypatch, 1)
    with D.batch_idle_race.idle_render([1]), pytest.raises(RuntimeError, match = "out of memory"):
        backend.generate(prompt = "p", seed = 7)
    assert not asked and pipe.seeds == [[7]]
    pipe.failures = 2
    assert backend.generate(prompt = "p", seed = 8)["seeds"] == [8]
    assert asked == ["card"] and pipe.seeds == [[7], [8], [8]]


@pytest.mark.parametrize(
    "native, cached, fits",
    [
        (300, 0, True),
        (8_000, 0, False),
        (7_000, 1_600, True),
        (7_000, 600, True),
        (7_900, 700, False),
    ],
)
def test_no_early_work_while_other_programs_fill_the_card(card, native, cached, fits):
    card.native, card.cached = native, cached
    state = SimpleNamespace(device = "cuda", pipe = SimpleNamespace())
    assert R.kernels_fit(state) is fits
    assert card.fraction == 1.0


def test_other_cards_never_ask_for_the_room(card, monkeypatch):
    card.native = 8_000
    monkeypatch.setattr(rocm_bf16, "is_rocm_torch", lambda _torch: False)
    assert R.kernels_fit(SimpleNamespace(device = "cuda")) is True and not card.emptied


def test_a_stop_while_layers_are_released_ends_the_picture(fake_runtime, tmp_path, monkeypatch):
    backend, pipe, _ = _streaming_backend(tmp_path, monkeypatch, 9, whole = False)
    calls = []

    def stop(
        state,
        mib,
        logger = None,
    ):
        calls.append(mib)
        backend.cancel_generate()
        return True

    monkeypatch.setattr(R, "stream_more", stop)
    with pytest.raises(RuntimeError):
        backend.generate(prompt = "p", seed = 7)
    assert calls == [768] and pipe.seeds == [[7]]


def test_a_denoiser_kept_whole_for_one_picture_is_not_pinned_again(
    fake_runtime, tmp_path, monkeypatch
):
    from core.inference import diffusion as D

    backend, pipe, asked = _streaming_backend(tmp_path, monkeypatch, 0, whole = False)
    pins = []
    monkeypatch.setattr(D, "_whole_tier_for_request", lambda *_a, **_k: (1.0, 2.0, 100))

    def pin(*_args, **_kwargs):
        pins.append(1)
        raise _FakeOutOfMemoryError("CUDA out of memory")

    monkeypatch.setattr(D, "pin_denoiser_for_call", pin)
    monkeypatch.setattr(D, "denoise_phase", _entered_at_once)
    assert backend.generate(prompt = "p", seed = 7)["seeds"] == [7]
    assert pins == [1] and asked == [768]


@contextlib.contextmanager
def _entered_at_once(_pipe, enter):
    enter()
    yield


def test_a_second_out_of_memory_is_the_users_error(fake_runtime, tmp_path, monkeypatch):
    asked = []
    monkeypatch.setattr(R, "give_up", lambda device: asked.append(device) or len(asked) == 1)
    backend, pipe = _load_zimage_backend(tmp_path), _FullCardPipe(9)
    object.__setattr__(backend._state, "pipe", pipe)
    with pytest.raises(RuntimeError, match = "out of memory"):
        backend.generate(prompt = "p", seed = 7)
    assert pipe.seeds == [[7], [7]]


@pytest.mark.parametrize("limited, rungs", [(True, ["room"]), (False, ["freed", "tiled"])])
def test_a_decode_tries_the_whole_card_before_a_slower_route(monkeypatch, limited, rungs):
    from core.inference import diffusion_vae_oom as V

    monkeypatch.setattr(R, "give_up", lambda device: limited)
    session = SimpleNamespace(free_others = lambda pipe: True, offload_vae = lambda: True)
    stats, tried = {}, []

    def attempt(tiled, eager, name):
        tried.append(tiled)
        if not limited and not tiled:
            raise _FakeOutOfMemoryError("CUDA out of memory")
        return "image"

    ok, out, rung = V._climb(
        SimpleNamespace(), session, V._ladder_steps(False, True), attempt, stats, None, None
    )
    assert ok and out == "image" and rung == rungs[-1] and len(tried) == len(rungs)


@pytest.mark.parametrize("batch", [1, 2])
def test_a_decode_on_the_whole_card_comes_before_one_by_one_and_tiles(monkeypatch, batch):
    from core.inference import diffusion_vae_oom as V

    class _Vae(torch.nn.Module):
        use_tiling = False

        def __init__(self):
            super().__init__()
            self.seen = []

        def enable_tiling(self):
            self.use_tiling = True

        def _decode(self, z):
            self.seen.append((len(z), self.use_tiling))
            if len(self.seen) == 1:
                raise _FakeOutOfMemoryError("CUDA out of memory")
            return z

        def decode(self, z):
            return self._decode(z)

    asked = []
    monkeypatch.setattr(R, "give_up", lambda device: asked.append(device) or len(asked) == 1)
    vae = _Vae()
    assert V.install(vae)
    vae.decode(torch.zeros(batch, 4, 2, 2))
    assert vae.seen == [(batch, False)] * 2


@pytest.mark.parametrize("failures", [1, 9])
def test_a_clip_that_ran_out_is_rendered_once_more(video_runtime, tmp_path, monkeypatch, failures):
    from core.inference import video

    asked, calls = [], []
    monkeypatch.setattr(
        video, "give_up_card_room", lambda device: asked.append(device) or len(asked) == 1
    )
    real = video._carried_call

    def call(pipe, kwargs, *rest):
        calls.append(kwargs["generator"])
        if len(calls) <= failures:
            raise _FakeOutOfMemoryError("CUDA out of memory")
        return real(pipe, kwargs, *rest)

    monkeypatch.setattr(video, "_carried_call", call)
    monkeypatch.setattr(sys.modules["torch"].cuda, "empty_cache", lambda: None, raising = False)
    backend = video.VideoBackend()
    _load_gguf(backend, tmp_path)
    clip = dict(prompt = "p", width = 256, height = 256, num_frames = 9, fps = 8)
    if failures == 1:
        backend.generate(**clip)
    else:
        with pytest.raises(RuntimeError, match = "out of memory"):
            backend.generate(**clip)
    assert len(calls) == 2


def _order(
    monkeypatch,
    module,
    target,
    name = "card_room",
):
    order = []

    @contextlib.contextmanager
    def room(*args, **kwargs):
        order.append("clip in" if kwargs.get("clip") else "in")
        yield
        order.append("out")

    monkeypatch.setattr(target, name, room)
    if hasattr(module, "render_thread"):
        run = module.render_thread.run
        monkeypatch.setattr(
            module.render_thread, "run", lambda key, fn: order.append("render") or run(key, fn)
        )
    return order


def test_every_picture_renders_inside_the_room(fake_runtime, tmp_path, monkeypatch):
    from core.inference import diffusion

    order = _order(monkeypatch, diffusion, R, "render_room")
    _load_zimage_backend(tmp_path).generate(prompt = "p", seed = 7)
    assert order == ["in", "render", "out"]


def test_every_clip_renders_inside_the_room(video_runtime, tmp_path, monkeypatch):
    from core.inference import video

    order = _order(monkeypatch, video, video, "render_room")
    backend = video.VideoBackend()
    _load_gguf(backend, tmp_path)
    backend.generate(prompt = "p", width = 256, height = 256, num_frames = 9, fps = 8)
    assert order == ["clip in", "render", "out"]


@pytest.mark.parametrize("fails", [False, True])
def test_a_clip_lifts_the_limit_once_when_its_decode_begins(
    video_runtime, tmp_path, monkeypatch, fails
):
    from core.inference import video

    order = _order(monkeypatch, video, video, "render_room")
    backend, real = video.VideoBackend(), video._carried_call
    _load_gguf(backend, tmp_path)
    state = backend._state
    state.pipe.vae.decode = lambda z: order.append("decode") or z

    def lift(asked):
        order.append("lift")
        assert asked is state
        if fails:
            raise RuntimeError("unreadable")

    def call(pipe, kwargs, *rest):
        out = real(pipe, kwargs, *rest)
        order.append("denoised")
        pipe.vae.decode(1)
        pipe.vae.decode(1)
        return out

    monkeypatch.setattr(video, "lift_for_decode", lift)
    monkeypatch.setattr(video, "_carried_call", call)
    backend.generate(prompt = "p", width = 256, height = 256, num_frames = 9, fps = 8)
    assert [x for x in order if x != "render"] == [
        "clip in",
        "denoised",
        "lift",
        "decode",
        "decode",
        "out",
    ]


def test_the_idle_compile_check_has_its_own_room(monkeypatch):
    from core.inference import diffusion_rocm_compile as C

    order, lock = _order(monkeypatch, C, R), threading.Lock()
    monkeypatch.setattr(C, "_IDLE_S", 0.0)
    monkeypatch.setattr(C, "rocm_compile_setting", lambda: "auto")
    monkeypatch.setattr(C, "rocm_block_compile_probe", lambda index: order.append("probe"))
    assert C.probe_when_idle(97, lock = lock, busy = lambda: False, wanted = lambda: True, mark = lambda: 0)
    C._IDLE_THREADS[97].join(10)
    assert order == ["in", "probe", "out"] and not lock.locked()


def test_the_background_compile_has_its_own_room(tmp_path, monkeypatch):
    from . import test_diffusion_bg_compile_float_seeds as B

    order = _order(monkeypatch, None, R)
    B._background_compile(tmp_path, torch.randn(2, 5, 16))
    assert order == ["in", "out"]
    torch._dynamo.reset()


def _after_the_first_steps(card, native, held, used):
    """PyTorch holds ``held`` MiB, ``used`` of them in use."""
    card.native, card.used, card.cached = native, used, held - used


def _ltx25_tile():
    vae = SimpleNamespace(
        spatial_compression_ratio = 32,
        temporal_compression_ratio = 8,
        decoder = torch.nn.Linear(1, 1, dtype = torch.bfloat16),
    )
    latents = SimpleNamespace(shape = (1, 128, 16, 22, 40), device = torch.device("cuda", 0))
    return video_ltx2_vae_tiles.plan_tiles(vae, latents)


# RX 9060 XT: MiB outside PyTorch, held, in use, set limit; the 22x19 tile was refused in each.
_REFUSED = {
    "GGUF INT8": (1_274, 14_290, 7_301, 14_809),
    "GGUF bf16": (1_341, 13_832, 7_349, 14_771),
    "Diffusers INT8": (1_234, 14_616, 7_430, 14_755),
}


@pytest.mark.parametrize("name", list(_REFUSED))
def test_the_first_decode_takes_the_tile_that_fits_the_limit(card, monkeypatch, name):
    native, held, used, limit = _REFUSED[name]
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda index = None: card.used * MIB)
    monkeypatch.setattr(
        torch.cuda, "mem_get_info", lambda index = None: (card.free * MIB, card.total * MIB)
    )
    state = _start_16gb(card)
    with R.render_room(state, clip = True):
        _after_the_first_steps(card, native, held, used)
        assert _ltx25_tile() == (22, 19)  # what the free memory alone gives
        card.native = card.total - limit - R.DECODE_ROOM_MIB
        assert not R.lift_for_decode(state)
        assert round(card.fraction * card.total) == limit
        card.native = native  # what the decode reads a moment later
        assert _ltx25_tile() == (22, 16)
    assert _ltx25_tile() == (22, 19)  # without a limit as before


def test_a_choice_from_free_memory_fits_the_limit(card, monkeypatch):
    reading = lambda index = None: (card.free * MIB, card.total * MIB)  # noqa: E731
    monkeypatch.setattr(torch.cuda, "mem_get_info", reading)
    card.used, card.cached = 20_000, 3_000
    assert R.mem_get_info("cuda") == reading()
    with R.card_room("cuda"):
        for device in ("cuda", "cuda:0", 0, None, torch.device("cuda")):
            free, total = R.mem_get_info(device)
            assert abs(free / MIB - (card.free - R.NEW_KERNELS_MIB)) <= 1 and total == reading()[1]
        assert R.mem_get_info("cuda:1") == reading() and R.over_limit_bytes("cpu") == 0
        card.cached += 9_000  # more than the limit: free plus cache still ends at the limit
        free = R.mem_get_info("cuda")[0]
        assert abs(free / MIB + card.cached + card.used - card.fraction * card.total) <= 1
        assert R.give_up("cuda") and R.mem_get_info("cuda") == reading()
    assert R.mem_get_info("cuda") == reading()
