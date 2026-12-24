# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""An accepted Stop skips the VAE and audio decode. Diffusers' Wan and LTX-2 pipelines only skip the remaining steps
after an interrupt and still decode the clip that Studio then discards. These run tiny real Diffusers pipelines on the
CPU through the real VideoBackend: Wan 2.2 (solo and a shared batch) and LTX-2.5 (one stage, two stages with the Stop
in stage two, and image-to-video). UNSLOTH_VIDEO_STOP_BEFORE_DECODE=0 restores the decode."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

pytest.importorskip("torch")

import core.inference.video as video_module  # noqa: E402
from core.inference.video_families import VIDEO_CANCELLED_MSG  # noqa: E402

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

import test_video_batch as wan  # noqa: E402
import test_video_batch_ltx25 as ltx  # noqa: E402
import test_video_batch_ltx25_i2v as ltx_i2v  # noqa: E402

saved = ltx.saved
_ENV = "UNSLOTH_VIDEO_STOP_BEFORE_DECODE"


def _switch(monkeypatch, enabled):
    if enabled:
        monkeypatch.delenv(_ENV, raising = False)
    else:
        monkeypatch.setenv(_ENV, "0")
        # Its checks inside the decode would end the render before the soundtrack.
        monkeypatch.setenv("UNSLOTH_VIDEO_STOP", "0")


def _count_decodes(
    monkeypatch,
    pipe,
    names = ("vae", "audio_vae"),
):
    """Calls into each decoder's own decode, under every Studio wrapper."""
    counts = {name: 0 for name in names}
    for name in names:
        owner = getattr(pipe, name, None)
        if owner is None:
            continue
        real = type(owner).decode

        def _decode(
            self,
            *args,
            _real = real,
            _name = name,
            **kwargs,
        ):
            counts[_name] += 1
            return _real(self, *args, **kwargs)

        monkeypatch.setattr(type(owner), "decode", _decode)
    return counts


def _stop_at_step(monkeypatch, backend, stop_at, video_ids):
    """Press Stop for each id right after scheduler step ``stop_at`` (1-based) returns; records the answers."""
    scheduler = backend._state.pipe.scheduler
    real = type(scheduler).step
    seen = {"n": 0}
    accepted: list = []
    account = video_module.current_account_id()

    # On the class: LTX-2 deep-copies the scheduler for its audio stream, which must not count (or step this one).
    def _step(self, *args, **kwargs):
        out = real(self, *args, **kwargs)
        if self is not scheduler:
            return out
        seen["n"] += 1
        if stop_at is not None and seen["n"] == stop_at:
            for video_id in video_ids:
                accepted.append(
                    backend.cancel_generate(expected_video_id = video_id, expected_account = account)
                )
        return out

    monkeypatch.setattr(type(scheduler), "step", _step)
    return seen, accepted


# ---- Wan 2.2 ----------------------------------------------------------------------------------------


@pytest.mark.parametrize("enabled", [True, False])
def test_a_wan_stop_skips_the_decode_and_the_next_render_is_unchanged(monkeypatch, saved, enabled):
    import numpy as np

    wan._wan_classes()
    with pytest.MonkeyPatch.context() as mp:
        backend = wan._backend(mp)
        wan._solo(backend, "a cat", 7, "ref")
    reference = np.asarray(saved.pop("ref")[0]).copy()

    _switch(monkeypatch, enabled)
    backend = wan._backend(monkeypatch)
    counts = _count_decodes(monkeypatch, backend._state.pipe, ("vae",))
    seen, accepted = _stop_at_step(monkeypatch, backend, 1, ["stopped"])
    wan._solo(backend, "a cat", 7, "stopped")
    assert accepted == [True]
    assert "stopped" not in saved
    assert backend._gen.get("error") == VIDEO_CANCELLED_MSG
    assert counts["vae"] == (0 if enabled else 1)
    assert "decode" not in vars(backend._state.pipe.vae)

    # The next render decodes once and is byte-identical to a render on a fresh load.
    seen["n"] = -(10**6)
    wan._solo(backend, "a cat", 7, "next")
    assert counts["vae"] == (1 if enabled else 2)
    assert np.array_equal(np.asarray(saved["next"][0]), reference)


@pytest.mark.parametrize("enabled", [True, False])
def test_a_wan_batch_every_member_stopped_skips_the_decode(monkeypatch, saved, enabled):
    wan._wan_classes()
    _switch(monkeypatch, enabled)
    backend = wan._backend(monkeypatch)
    counts = _count_decodes(monkeypatch, backend._state.pipe, ("vae",))
    _, accepted = _stop_at_step(monkeypatch, backend, 1, ["ride", "lead"])
    wan._start_pair(backend)
    wan._wait_idle(backend)
    assert accepted == [True, True]
    assert saved == {}
    # Kill switch off: the shared denoise still decodes (here the job's own row: its Stop sets the batch's own event
    # once the rider had stopped, so the row filter reads that row as live).
    assert counts["vae"] == (0 if enabled else 1)


def test_a_wan_batch_with_one_member_stopped_still_decodes_the_other(monkeypatch, saved):
    wan._wan_classes()
    backend = wan._backend(monkeypatch)
    counts = _count_decodes(monkeypatch, backend._state.pipe, ("vae",))
    _, accepted = _stop_at_step(monkeypatch, backend, 1, ["lead"])
    wan._start_pair(backend)
    wan._wait_idle(backend)
    assert accepted == [True]
    assert set(saved) == {"ride"}
    assert counts["vae"] == 1


# ---- LTX-2.5 ----------------------------------------------------------------------------------------


def _ltx_backend(monkeypatch, enabled, two_stage):
    ltx._ltx2_modules()
    from core.inference import video_ltx25

    monkeypatch.setenv(video_ltx25.TWO_STAGE_ENV, "1" if two_stage else "0")
    _switch(monkeypatch, enabled)
    return ltx._backend(monkeypatch, [])


@pytest.mark.parametrize("enabled", [True, False])
@pytest.mark.parametrize(
    "two_stage, stop_at",
    # Two stages: 8 stage-one steps return latents, then 3 stage-two steps; step 9 is stage two's first.
    [(True, 9), (True, 11), (False, 2)],
    ids = ["stage2_first", "stage2_last", "one_stage"],
)
def test_an_ltx25_stop_skips_the_video_and_audio_decode(
    monkeypatch, saved, enabled, two_stage, stop_at
):
    backend = _ltx_backend(monkeypatch, enabled, two_stage)
    pipe = backend._state.pipe
    counts = _count_decodes(monkeypatch, pipe)
    seen, accepted = _stop_at_step(monkeypatch, backend, stop_at, ["stopped"])
    ltx._solo(backend, "a cat", 3, "stopped")
    assert accepted == [True]
    assert seen["n"] == stop_at
    assert "stopped" not in saved
    assert backend._gen.get("error") == VIDEO_CANCELLED_MSG
    assert counts == ({"vae": 0, "audio_vae": 0} if enabled else {"vae": 1, "audio_vae": 1})
    assert "decode" not in vars(pipe.vae) and "decode" not in vars(pipe.audio_vae)

    seen["n"] = -(10**6)
    ltx._solo(backend, "a cat", 3, "next")
    assert "next" in saved
    assert counts == ({"vae": 1, "audio_vae": 1} if enabled else {"vae": 2, "audio_vae": 2})


@pytest.mark.parametrize("enabled", [True, False])
def test_an_ltx25_image_to_video_stage2_stop_skips_the_decode(monkeypatch, saved, enabled):
    from core.inference import video_ltx25

    ltx._ltx2_modules()
    monkeypatch.setenv(video_ltx25.TWO_STAGE_ENV, "1")
    monkeypatch.setattr(video_ltx25, "LTX25_FIRST_FRAME_LONG_EDGE", 64)
    _switch(monkeypatch, enabled)
    backend = ltx._backend(monkeypatch, [])
    pipe = backend._state.pipe
    counts = _count_decodes(monkeypatch, pipe)
    _, accepted = _stop_at_step(monkeypatch, backend, 9, ["stopped"])
    ltx_i2v._solo(backend, "a cat", 3, "stopped", ltx_i2v.RED)
    assert accepted == [True]
    assert "stopped" not in saved
    # The condition pipeline shares the loaded pipe's decoders.
    assert video_ltx25.condition_pipe(pipe).vae is pipe.vae
    assert counts == ({"vae": 0, "audio_vae": 0} if enabled else {"vae": 1, "audio_vae": 1})


@pytest.mark.parametrize("two_stage, stop_at", [(True, 2), (True, 1), (False, 1)])
@pytest.mark.parametrize("enabled", [True, False])
def test_ltx25_stop_during_condition_encode_skips_the_first_step(
    monkeypatch, saved, two_stage, stop_at, enabled
):
    import numpy as np
    from core.inference import video_ltx25

    env = "UNSLOTH_LTX25_STOP_BEFORE_DENOISE"
    monkeypatch.setattr(video_ltx25, "LTX25_FIRST_FRAME_LONG_EDGE", 64)
    backend = _ltx_backend(monkeypatch, True, two_stage)
    monkeypatch.delenv(ltx.video_batch.ENV, raising = False)
    pipe = backend._state.pipe
    monkeypatch.setenv(env, "0")
    ltx_i2v._solo(backend, "a cat", 3, "ref", ltx_i2v.RED)
    if enabled:
        monkeypatch.delenv(env)
    account = video_module.current_account_id()
    encodes, accepted, forwards = [], [], []

    def stop(module, args):
        encodes.append(len(forwards))
        if len(encodes) == stop_at:
            accepted.append(
                backend.cancel_generate(expected_video_id = "stopped", expected_account = account)
            )

    with (
        pipe.vae.encoder.register_forward_pre_hook(stop),
        pipe.transformer.register_forward_pre_hook(lambda *args: forwards.append(1)),
    ):
        ltx_i2v._solo(backend, "a cat", 3, "stopped", ltx_i2v.RED)
    assert accepted == [True]
    assert encodes == [0, 8][:stop_at]
    assert len(forwards) == encodes[-1] + (0 if enabled else 1)
    assert backend._gen.get("error") == VIDEO_CANCELLED_MSG
    assert "stopped" not in saved
    assert "progress_bar" not in vars(video_ltx25.condition_pipe(pipe))

    ltx_i2v._solo(backend, "a cat", 3, "next", ltx_i2v.RED)
    for ref, actual in zip(ltx._clip(saved, "ref"), ltx._clip(saved, "next")):
        assert ref is not None
        np.testing.assert_array_equal(ref, actual)


@pytest.mark.parametrize("stopped", [("leader",), ("leader", "rider")])
def test_ltx25_batch_stops_before_the_first_step_only_when_every_member_stopped(
    monkeypatch, saved, stopped
):
    import numpy as np
    from core.inference import video_ltx25

    monkeypatch.setattr(video_ltx25, "LTX25_FIRST_FRAME_LONG_EDGE", 64)
    backend = _ltx_backend(monkeypatch, True, True)
    monkeypatch.setenv(ltx.video_batch.ENV, "force")
    pipe = backend._state.pipe
    ltx_i2v._solo(backend, "a dog", 5, "ref", ltx_i2v.BLUE)
    account = video_module.current_account_id()
    accepted, forwards = [], []

    def stop(module, args):
        if not accepted:
            for video_id in stopped:
                accepted.append(
                    backend.cancel_generate(expected_video_id = video_id, expected_account = account)
                )

    with (
        pipe.vae.encoder.register_forward_pre_hook(stop),
        pipe.transformer.register_forward_pre_hook(lambda *args: forwards.append(1)),
    ):
        ltx_i2v._batch(
            backend,
            [("a cat", 3, "leader", ltx_i2v.RED), ("a dog", 5, "rider", ltx_i2v.BLUE)],
        )
    assert accepted == [True] * len(stopped)
    assert "leader" not in saved
    if len(stopped) == 2:
        assert forwards == [] and "rider" not in saved
        return
    assert forwards
    for ref, actual in zip(ltx._clip(saved, "ref"), ltx._clip(saved, "rider")):
        ref, actual = np.asarray(ref, dtype = np.float32), np.asarray(actual, dtype = np.float32)
        np.testing.assert_allclose(ref, actual, atol = 1.0 if ref.max() > 2 else 1e-4)
