# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A clip stopped mid-denoise in a shared video batch skips its decode (video_batch.per_row_decode,
video_frames.uint8_video_frames); every other clip decodes exactly as before."""

from __future__ import annotations

import importlib.util
import os
import threading
import types
import weakref

import pytest

torch = pytest.importorskip("torch")


class _FakeOutput:
    def __init__(self, sample):
        self.sample = sample


def _make_fake_pipe(
    decode_calls: list[int],
    audio_calls: list[int],
    vocoder_calls: list[int],
    *,
    track_refs: list | None = None,
):
    # The fake pipe borrows diffusers' real VaeImageProcessor, which Backend CI does not install;
    # studio-vae-seam-guard.yml runs these tests with the pinned diffusers and requires it there.
    if importlib.util.find_spec("diffusers") is None:
        if os.environ.get("UNSLOTH_VIDEO_BATCH_DECODE_REQUIRE") == "1":
            pytest.fail("UNSLOTH_VIDEO_BATCH_DECODE_REQUIRE=1 but diffusers is not installed")
        pytest.skip(
            reason = "the fake video pipe needs diffusers' VaeImageProcessor (run by studio-vae-seam-guard.yml)"
        )
    from diffusers.image_processor import VaeImageProcessor

    class _FakeVAE:
        def decode(self, z, *args, **kwargs):
            row_id = int(z[0, 0, 0, 0, 0].item())
            decode_calls.append(row_id)
            if track_refs is not None:
                # Every prior row's temporary output tensor must already have been released.
                assert all(r() is None for r in track_refs), "prior decoded row tensor still alive!"
            # Map row_id to distinct deterministic pixels in [-1, 1] -> [0, 1] after denormalize.
            val = -0.8 + 0.4 * row_id
            out = torch.full((1, 3, 2, 4, 4), val, dtype = torch.float32)
            if track_refs is not None:
                track_refs.append(weakref.ref(out))
            return _FakeOutput(out)

    class _FakeAudioVAE:
        def decode(self, z, *args, **kwargs):
            row_id = int(z[0, 0, 0].item())
            audio_calls.append(row_id)
            return _FakeOutput(torch.full((1, 2, 8), float(row_id + 1), dtype = torch.float32))

    class _FakeVocoder:
        def forward(self, mel, *args, **kwargs):
            row_id = int(mel[0, 0, 0].item()) - 1
            vocoder_calls.append(row_id)
            return torch.full((1, 16), float(row_id + 10), dtype = torch.float32)

        __call__ = forward

    class _FakeVideoProcessor(VaeImageProcessor):
        def postprocess_video(
            self,
            video,
            output_type = "np",
            **kwargs,
        ):
            raise AssertionError("uint8_video_frames should handle CPU float tensors directly")

    return types.SimpleNamespace(
        vae = _FakeVAE(),
        audio_vae = _FakeAudioVAE(),
        vocoder = _FakeVocoder(),
        video_processor = _FakeVideoProcessor(do_resize = False, do_normalize = True),
    )


def test_per_row_decode_skips_cancelled_rows_and_preserves_survivors():
    from core.inference import video_batch
    from core.inference.video_frames import finite_video_decode, uint8_video_frames

    # Baseline: all 4 rows live.
    d_all, a_all, v_all = [], [], []
    pipe_all = _make_fake_pipe(d_all, a_all, v_all)
    z_vid = torch.arange(4, dtype = torch.float32).view(4, 1, 1, 1, 1).expand(4, 4, 2, 2, 2).clone()
    z_aud = torch.arange(4, dtype = torch.float32).view(4, 1, 1).expand(4, 2, 4).clone()

    with (
        finite_video_decode(pipe_all),
        video_batch.per_row_decode(pipe_all, lambda: 4),
        uint8_video_frames(pipe_all),
    ):
        vid_all = pipe_all.vae.decode(z_vid).sample
        aud_all = pipe_all.audio_vae.decode(z_aud).sample
        wav_all = pipe_all.vocoder.forward(aud_all)
        frames_all = pipe_all.video_processor.postprocess_video(vid_all, output_type = "np")

    assert d_all == [0, 1, 2, 3]
    assert a_all == [0, 1, 2, 3]
    assert v_all == [0, 1, 2, 3]

    # Now cancel rows 0, 2, 3 mid-denoise: only row 1 survives.
    events = [threading.Event() for _ in range(4)]
    for idx in (0, 2, 3):
        events[idx].set()
    row_cancelled = lambda i: events[i].is_set()

    d_c, a_c, v_c = [], [], []
    pipe_c = _make_fake_pipe(d_c, a_c, v_c)
    with (
        finite_video_decode(pipe_c),
        video_batch.per_row_decode(pipe_c, lambda: 4, row_cancelled = row_cancelled),
        uint8_video_frames(pipe_c, row_cancelled = row_cancelled),
    ):
        vid_c = pipe_c.vae.decode(z_vid).sample
        aud_c = pipe_c.audio_vae.decode(z_aud).sample
        wav_c = pipe_c.vocoder.forward(aud_c)
        frames_c = pipe_c.video_processor.postprocess_video(vid_c, output_type = "np")

    assert d_c == [1]
    assert a_c == [1]
    assert v_c == [1]
    assert vid_c.shape == vid_all.shape
    assert aud_c.shape == aud_all.shape
    assert wav_c.shape == wav_all.shape
    assert frames_c.shape == frames_all.shape
    # Survivor row 1 is bit-identical across video, audio, vocoder, and uint8 frames.
    assert torch.equal(vid_c[1], vid_all[1])
    assert torch.equal(aud_c[1], aud_all[1])
    assert torch.equal(wav_c[1], wav_all[1])
    assert torch.equal(frames_c[1], frames_all[1])
    # Cancelled rows are finite zero placeholders.
    for idx in (0, 2, 3):
        assert torch.all(vid_c[idx] == 0)
        assert torch.all(frames_c[idx] == 0)


def test_per_row_decode_cancel_skip_respects_kill_switch(monkeypatch):
    from core.inference import video_batch

    monkeypatch.setenv(video_batch.SKIP_CANCELLED_DECODE_ENV, "0")
    events = [threading.Event() for _ in range(3)]
    events[0].set()
    events[2].set()
    d_calls, a_calls, v_calls = [], [], []
    pipe = _make_fake_pipe(d_calls, a_calls, v_calls)
    z_vid = torch.arange(3, dtype = torch.float32).view(3, 1, 1, 1, 1).expand(3, 4, 2, 2, 2).clone()

    with video_batch.per_row_decode(pipe, lambda: 3, row_cancelled = lambda i: events[i].is_set()):
        pipe.vae.decode(z_vid)

    assert d_calls == [0, 1, 2]


def _decode_rows(row_cancelled, count = 4):
    from core.inference import video_batch
    from core.inference.video_frames import finite_video_decode, uint8_video_frames

    d, a, v = [], [], []
    pipe = _make_fake_pipe(d, a, v)
    z_vid = (
        torch.arange(count, dtype = torch.float32)
        .view(count, 1, 1, 1, 1)
        .expand(count, 4, 2, 2, 2)
        .clone()
    )
    z_aud = torch.arange(count, dtype = torch.float32).view(count, 1, 1).expand(count, 2, 4).clone()
    with (
        finite_video_decode(pipe),
        video_batch.per_row_decode(pipe, lambda: count, row_cancelled = row_cancelled),
        uint8_video_frames(pipe, row_cancelled = row_cancelled),
    ):
        vid = pipe.vae.decode(z_vid).sample
        aud = pipe.audio_vae.decode(z_aud).sample
        wav = pipe.vocoder.forward(aud)
        frames = pipe.video_processor.postprocess_video(vid, output_type = "np")
    return (d, a, v), (vid, aud, wav, frames)


@pytest.mark.parametrize("flags", [None, (False,) * 4, (True,) * 4])
def test_no_stop_or_every_row_stopped_decodes_every_row_unchanged(flags):
    calls, outs = _decode_rows(None if flags is None else (lambda i: flags[i]))
    ref_calls, ref_outs = _decode_rows(None)
    assert calls == ref_calls == ([0, 1, 2, 3],) * 3
    for got, want in zip(outs, ref_outs):
        assert got.dtype == want.dtype and torch.equal(got, want)


def test_a_tuple_returning_decoder_keeps_its_extra_outputs():
    from core.inference import video_batch

    calls = []

    def inner(z, scale):
        calls.append(int(z[0, 0].item()))
        return (z * scale, "extra")

    z = torch.arange(3, dtype = torch.float32).view(3, 1).expand(3, 2).clone() + 1
    scale = torch.tensor([2.0, 3.0, 4.0]).view(3, 1)
    out, extra = video_batch._row_split(inner, lambda i: i == 1)(z, scale)
    assert calls == [1, 3] and extra == "extra"
    assert torch.equal(out[0], z[0] * 2) and torch.equal(out[2], z[2] * 4)
    assert torch.equal(out[1], torch.zeros(2))


# ---- the real VideoBackend path: a tiny Wan batch on the CPU ---------------------------------------


def _helpers():
    import importlib.util
    import pathlib
    import sys

    name = "_decode_cancel_video_batch_helpers"
    if name not in sys.modules:
        path = pathlib.Path(__file__).with_name("test_video_batch.py")
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_vb = _helpers()
saved = _vb.saved


def _pair_with_stop(
    monkeypatch,
    stop,
    kill_switch = False,
):
    """lead + ride share a denoise; ``stop`` ("ride" / "lead" / None) stops after the first step."""
    import core.inference.video as video_module
    from core.inference import video_batch

    if kill_switch:
        monkeypatch.setenv(video_batch.SKIP_CANCELLED_DECODE_ENV, "0")
    if os.environ.get("UNSLOTH_VIDEO_BATCH_DECODE_REQUIRE") == "1":
        try:
            _vb._wan_classes()
        except pytest.skip.Exception as exc:
            pytest.fail(
                f"UNSLOTH_VIDEO_BATCH_DECODE_REQUIRE=1 but the tiny Wan pipeline cannot load: {exc}"
            )
    backend = _vb._backend(monkeypatch)
    vae = backend._state.pipe.vae
    real_decode = type(vae).decode
    decodes: list = []

    def _decode(self, z, *args, **kwargs):
        decodes.append(int(z.shape[0]))
        return real_decode(self, z, *args, **kwargs)

    monkeypatch.setattr(type(vae), "decode", _decode)
    reached, release = _vb._hold_steps(monkeypatch, backend)
    _vb._start_pair(backend)
    assert reached.wait(60)
    if stop is not None:
        account = video_module.current_account_id()
        assert backend.cancel_generate(expected_video_id = stop, expected_account = account)
    release.set()
    _vb._wait_idle(backend)
    return decodes


@pytest.mark.parametrize("stop", ["ride", "lead"])
def test_a_stopped_clip_in_a_shared_denoise_is_not_decoded_and_the_other_clip_is_unchanged(
    monkeypatch, saved, stop
):
    import numpy as np

    with pytest.MonkeyPatch.context() as mp:
        full = _pair_with_stop(mp, None)
    reference = {key: np.asarray(saved[key][0]).copy() for key in ("lead", "ride")}
    assert full == [1, 1]
    saved.clear()
    with pytest.MonkeyPatch.context() as mp:
        decodes = _pair_with_stop(mp, stop)
    keep = "lead" if stop == "ride" else "ride"
    # Only the clip still wanted reaches the VAE; the stopped clip is never saved.
    assert decodes == [1]
    assert set(saved) == {keep}
    assert np.array_equal(np.asarray(saved[keep][0]), reference[keep])
    saved.clear()
    with pytest.MonkeyPatch.context() as mp:
        decodes = _pair_with_stop(mp, stop, kill_switch = True)
    assert decodes == [1, 1]
    assert set(saved) == {keep}
    assert np.array_equal(np.asarray(saved[keep][0]), reference[keep])
