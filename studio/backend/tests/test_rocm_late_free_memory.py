# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A Radeon's driver counts memory that PyTorch gave back as used for a moment more. A size check that reads the card in
that moment must not refuse a clip or a picture that fits (LTX-2.5's sixth clip on an RX 9060 XT 16 GB)."""

from __future__ import annotations

import contextlib
import dataclasses
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

import test_video_batch_ltx25 as base  # noqa: E402
import test_video_batch_ltx25_i2v as i2v  # noqa: E402

from core.inference import diffusion_memory, rocm_bf16, video, video_stream_residency  # noqa: E402
from core.inference import rocm_card_room as R  # noqa: E402
from utils import hardware  # noqa: E402

from .test_diffusion_backend import _load_zimage_backend, fake_runtime  # noqa: E402, F401 - fixture
from .test_rocm_card_room import MIB, _Card  # noqa: E402

saved = base.saved
stages = base.stages
backend = i2v.backend
LATE_S = 0.3


@pytest.fixture
def card(monkeypatch):
    """The RX 9060 XT before that clip: 7.1 GiB of the model, 7.2 GiB of PyTorch's cache."""
    card = _Card(monkeypatch)
    card.total, card.used, card.cached, card.native = 16_304, 7_232, 7_388, 1_203
    card.late_s = LATE_S

    def read(*_args, **_kwargs):
        return card.free * MIB, card.total * MIB

    monkeypatch.setattr(hardware, "trusted_mem_get_info", read)
    monkeypatch.setattr(torch.cuda, "mem_get_info", read)
    monkeypatch.setattr(
        diffusion_memory, "cuda_reusable_cache_bytes", lambda *_a: card.cached * MIB
    )
    return card


def _error(backend, monkeypatch, card, floor_mib, **state):
    """The error of one clip of a streamed load whose residency fit has just emptied the cache."""
    monkeypatch.setattr(video_stream_residency, "arm_request", lambda *a, **k: None)
    monkeypatch.setattr(video_stream_residency, "applies", lambda *a, **k: True)
    monkeypatch.setattr(video_stream_residency, "fit_for_request", lambda *a, **k: card._empty())
    # a load's fifth and later clips
    monkeypatch.setattr(video, "render_room", lambda *a, **k: contextlib.nullcontext())
    real = backend._state
    backend._state = dataclasses.replace(
        real,
        **{"device": "cuda", "offload_policy": "streaming", "vram_floor_mib": floor_mib, **state},
    )
    i2v._solo(
        backend, "a cat on a sofa", 11, "clip", None
    )  # without a card the clip itself stops later
    backend._state = real
    return backend._gen.get("error") or ""


def test_a_clip_that_fits_is_not_refused_while_the_driver_is_late(
    backend, saved, monkeypatch, card
):
    error = _error(backend, monkeypatch, card, 9_000)
    assert "of available VRAM" not in error
    assert LATE_S <= card.now <= LATE_S + 0.03


def test_a_clip_that_does_not_fit_is_still_refused(backend, saved, monkeypatch, card):
    error = _error(backend, monkeypatch, card, 15_000)
    assert "of available VRAM" in error and "needs about 16.6 GiB" in error
    assert R._GIVEN_BACK_S <= card.now <= R._GIVEN_BACK_S + 0.03


@pytest.mark.parametrize("case", ["the driver is on time", "not a Radeon"])
def test_other_clips_do_not_wait(backend, saved, monkeypatch, card, case):
    if case == "not a Radeon":
        monkeypatch.setattr(rocm_bf16, "is_rocm_torch", lambda _torch: False)
    else:
        card.late_s = 0.0
    error = _error(backend, monkeypatch, card, 9_000)
    assert ("of available VRAM" in error) == (case == "not a Radeon")
    assert card.now == 0.0


def test_a_clip_on_split_cards_is_not_refused_either(backend, saved, monkeypatch, card):
    card._empty()
    error = _error(
        backend, monkeypatch, card, None, vram_split_cards = ((0, 6_000, True, True, True),)
    )
    assert "of available VRAM" not in error
    assert LATE_S <= card.now <= LATE_S + 0.03


@pytest.mark.parametrize("fits", [True, False])
@pytest.mark.parametrize("radeon", [True, False])
def test_a_picture_is_checked_again_before_it_is_refused(
    fake_runtime, tmp_path, monkeypatch, fits, radeon
):  # noqa: F811
    from core.inference import diffusion

    now, asked = [0.0], []
    clock = SimpleNamespace(
        monotonic = lambda: now[0], sleep = lambda s: now.__setitem__(0, now[0] + s)
    )
    monkeypatch.setattr(R, "time", clock)
    monkeypatch.setattr(R, "discrete_rocm_card", lambda _device: 0 if radeon else None)
    late = lambda: not fits or now[0] < LATE_S  # noqa: E731
    monkeypatch.setattr(diffusion, "_guard_refuses", lambda _kwargs: late())

    def guard(**_kwargs):
        asked.append(now[0])
        if late():
            raise diffusion.ImageActivationShortfallError("needs more memory")
        return SimpleNamespace(action = "run", overridden = False, message = None)

    monkeypatch.setattr(diffusion, "raise_on_image_activation_shortfall", guard)
    backend = _load_zimage_backend(tmp_path)
    if fits and radeon:
        backend.generate(prompt = "p", seed = 7)
        assert LATE_S <= now[0] <= LATE_S + 0.03
    else:
        with pytest.raises(diffusion.ImageActivationShortfallError, match = "needs more memory"):
            backend.generate(prompt = "p", seed = 7)
        assert now[0] == (0.0 if not radeon else pytest.approx(R._GIVEN_BACK_S, abs = 0.03))
