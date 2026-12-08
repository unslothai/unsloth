# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Queued LTX-2.5 image-to-video clips that share one denoise (video_batch): each row is built from its own start
frame (its own CRF round trip, VAE encode, first-frame overwrite and noise draw, in both stages), a neighbour never
changes a clip, each clip's prompt still reaches the encoder alone through the condition pipeline, and text-to-video and
image-to-video clips never share a batch. Auto renders them one at a time unless UNSLOTH_VIDEO_BATCH_LTX25_I2V=1 or
UNSLOTH_VIDEO_BATCH=force.

The numeric tests run the tiny real Diffusers LTX-2 pipeline of test_video_batch_ltx25 on the CPU through the real
VideoBackend; they skip where this Diffusers has no LTX-2 pipeline."""

from __future__ import annotations

import base64
import io
import sys
import types
from pathlib import Path

import pytest

import core.inference.video as video_module
from core.inference import video_batch
from core.inference.video_families import VIDEO_GENERATION_BUSY_MSG

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

import test_video_batch_ltx25 as base  # noqa: E402

saved = base.saved
stages = base.stages
_SHAPE = base._SHAPE


def _png(
    colour,
    pattern = 0,
    size = (48, 32),
) -> str:
    from PIL import Image

    image = Image.new("RGB", size, colour)
    for x in range(0, size[0], 3):
        for y in range(pattern % 5, size[1], 5):
            image.putpixel((x, y), (255 - colour[0], 255 - colour[1], 255 - colour[2]))
    buf = io.BytesIO()
    image.save(buf, format = "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


RED, BLUE, GREEN = _png((200, 30, 30)), _png((30, 30, 200), 2), _png((30, 180, 60), 4)
_I2V_ENV = "UNSLOTH_VIDEO_BATCH_LTX25_I2V"


@pytest.fixture
def backend(monkeypatch):
    from core.inference import video_ltx25

    monkeypatch.setenv(_I2V_ENV, "1")
    # The reference scales a start frame to a 1536 px long side before its CRF round trip; a tiny canvas needs less.
    monkeypatch.setattr(video_ltx25, "LTX25_FIRST_FRAME_LONG_EDGE", 64)
    calls: list = []
    backend = base._backend(monkeypatch, calls)
    backend.encode_calls = calls
    return backend


def _solo(backend, prompt, seed, video_id, first_frame):
    backend.begin_generate(
        prompt = prompt, seed = seed, video_id = video_id, first_frame = first_frame, **_SHAPE
    )
    base._wait_idle(backend)


def _batch(backend, rows):
    """rows: (prompt, seed, video_id, first_frame); the first starts the job, the rest join it."""
    (prompt, seed, video_id, frame), *rest = rows
    backend.begin_generate(
        prompt = prompt,
        seed = seed,
        video_id = video_id,
        first_frame = frame,
        batch_open = True,
        **_SHAPE,
    )
    for prompt, seed, video_id, frame in rest:
        backend.begin_generate(
            prompt = prompt, seed = seed, video_id = video_id, first_frame = frame, join = True, **_SHAPE
        )
    assert backend.seal_batch() == len(rows)
    base._wait_idle(backend)


# ---- numerics on a tiny real pipeline ----------------------------------------------------------


def test_each_batched_first_frame_clip_is_its_own_solo_render(backend, saved, stages):
    import numpy as np

    pipe = backend._state.pipe
    _solo(backend, "a cat on a sofa", 11, "solo-cat", RED)
    _solo(backend, "a dog in the snow", 22, "solo-dog", BLUE)
    backend.encode_calls.clear()
    rows_seen: list = []
    pipe.transformer.register_forward_pre_hook(
        lambda module, args, kwargs: rows_seen.append(int(kwargs["hidden_states"].shape[0])),
        with_kwargs = True,
    )
    encodes: list = []
    real_encode = pipe.vae.encode
    pipe.vae.encode = lambda x, *a, **k: encodes.append(int(x.shape[0])) or real_encode(x, *a, **k)
    before = video_batch.counts()
    _batch(
        backend,
        [("a cat on a sofa", 11, "b-cat", RED), ("a dog in the snow", 22, "b-dog", BLUE)],
    )
    after = video_batch.counts()
    assert after["batches"] == before["batches"] + 1
    assert after["rows"] == before["rows"] + 2
    # One denoiser call per step holds both clips (8 distilled steps, plus 3 in stage two).
    steps = 8 + (3 if stages == "two_stage" else 0)
    assert rows_seen == [2] * steps
    # Each start frame is encoded alone, once per stage, as in its own render.
    assert encodes == [1, 1] * (2 if stages == "two_stage" else 1)
    # Each clip's prompt reaches the encoder alone, through the condition pipeline too.
    assert backend.encode_calls and all(
        len(p) == 1 for p in backend.encode_calls
    ), backend.encode_calls

    for batched, solo in (("b-cat", "solo-cat"), ("b-dog", "solo-dog")):
        frames, audio = base._clip(saved, batched)
        solo_frames, solo_audio = base._clip(saved, solo)
        assert frames.shape == solo_frames.shape and audio.shape == solo_audio.shape
        # A batch-shape GEMM floor (float32 here), never a neighbour's frame, noise or prompt.
        assert np.abs(frames.astype(np.int16) - solo_frames.astype(np.int16)).max() <= 1
        assert np.abs(audio - solo_audio).max() < 1e-4
        assert saved[batched][1]["conditioning"] == saved[solo][1]["conditioning"]
    cat, dog = base._clip(saved, "solo-cat"), base._clip(saved, "solo-dog")
    assert np.abs(cat[0].astype(np.int16) - dog[0].astype(np.int16)).max() > 8


@pytest.mark.parametrize("target_row", [0, 1])
def test_a_neighbours_start_frame_prompt_and_seed_never_change_a_clip(
    backend, saved, stages, target_row
):
    import numpy as np

    target = ("a red fox in fresh snow", 7, RED)

    def rows(tag, neighbour):
        out = [None, None]
        out[target_row] = (target[0], target[1], f"{tag}-{target_row}", target[2])
        other = 1 - target_row
        out[other] = (neighbour[0], neighbour[1], f"{tag}-{other}", neighbour[2])
        return out

    _batch(backend, rows("a", ("a boat at sea", 1, BLUE)))
    _batch(backend, rows("b", ("a very long and loud parade with drums", 91, GREEN)))
    frames_a, audio_a = base._clip(saved, f"a-{target_row}")
    frames_b, audio_b = base._clip(saved, f"b-{target_row}")
    # Same execution shape, only the neighbour changed: the target clip is bit-identical, frames and soundtrack.
    assert np.array_equal(frames_a, frames_b)
    assert np.array_equal(audio_a, audio_b)
    other = 1 - target_row
    assert not np.array_equal(
        base._clip(saved, f"a-{other}")[0], base._clip(saved, f"b-{other}")[0]
    )


@pytest.mark.parametrize(
    "batch_mode, switch, joins",
    [("auto", None, False), ("auto", "1", True), ("force", "0", False)],
)
def test_auto_renders_first_frame_clips_one_at_a_time_until_opted_in(
    backend, saved, monkeypatch, batch_mode, switch, joins
):
    monkeypatch.setenv(video_batch.ENV, batch_mode)
    if batch_mode == "auto":
        # A CPU load never batches on Auto; take the load gate out so only the first-frame switch decides.
        monkeypatch.setattr(video_batch, "load_decline_reason", lambda state: None)
    if switch is None:
        monkeypatch.delenv(_I2V_ENV, raising = False)
    else:
        monkeypatch.setenv(_I2V_ENV, switch)
    backend.begin_generate(
        prompt = "a cat", seed = 1, video_id = "k1", first_frame = RED, batch_open = True, **_SHAPE
    )
    if joins:
        backend.begin_generate(
            prompt = "a dog", seed = 2, video_id = "k2", first_frame = BLUE, join = True, **_SHAPE
        )
    else:
        with pytest.raises(RuntimeError, match = VIDEO_GENERATION_BUSY_MSG):
            backend.begin_generate(
                prompt = "a dog", seed = 2, video_id = "k2", first_frame = BLUE, join = True, **_SHAPE
            )
    backend.seal_batch()
    base._wait_idle(backend)
    assert "k1" in saved and ("k2" in saved) == joins


def test_a_text_clip_never_joins_a_first_frame_batch(backend, saved):
    backend.begin_generate(
        prompt = "a cat", seed = 1, video_id = "i1", first_frame = RED, batch_open = True, **_SHAPE
    )
    with pytest.raises(RuntimeError, match = VIDEO_GENERATION_BUSY_MSG):
        backend.begin_generate(prompt = "a dog", seed = 2, video_id = "t1", join = True, **_SHAPE)
    backend.seal_batch()
    base._wait_idle(backend)
    assert "i1" in saved and "t1" not in saved


# ---- the condition pipeline's prompt encoder ---------------------------------------------------


def test_the_condition_pipeline_encodes_through_the_pipes_current_encoder(monkeypatch):
    """Built once and cached, the condition pipeline must still see a per-clip encoder a batch installs later on the
    pipe; a copy of the pipe's encoder taken at build time would encode every clip's prompt as one batch."""
    from core.inference import video_ltx25

    calls: list = []
    pipe = base._tiny_ltx25(calls)
    cond = video_ltx25.condition_pipe(pipe)  # built by an earlier solo image-to-video render
    assert video_ltx25.condition_pipe(pipe) is cond
    kwargs = dict(do_classifier_free_guidance = False, device = "cpu")
    with video_batch.per_row_encode(pipe):
        cond.encode_prompt(prompt = ["a cat on a sofa", "a dog"], negative_prompt = None, **kwargs)
    assert calls == [["a cat on a sofa"], ["a dog"]]
    calls.clear()
    # Outside a batch it is the pipe's own encoder again.
    cond.encode_prompt(prompt = "a fox", negative_prompt = None, **kwargs)
    assert calls == [["a fox"]]


# ---- per-row conditions, on a stub ------------------------------------------------------------


class _Condition:
    def __init__(
        self,
        frames,
        index = 0,
        strength = 1.0,
        crf = 18,
    ):
        self.frames, self.index, self.strength, self.crf = frames, index, strength, crf


class _Runner:
    """Records each ``prepare_latents`` call; a row's latents carry its start frame's id and its generator's."""

    def __init__(self):
        self.seen: list = []

    def prepare_latents(
        self,
        conditions = None,
        batch_size = 1,
        num_channels_latents = 4,
        height = 8,
        width = 8,
        num_frames = 9,
        frame_rate = 24.0,
        noise_scale = 1.0,
        dtype = None,
        device = None,
        generator = None,
        latents = None,
    ):
        import torch

        frames = [c.frames for c in conditions]
        self.seen.append(
            dict(
                frames = frames,
                strength = [c.strength for c in conditions],
                batch_size = batch_size,
                generator = generator,
                latents = None if latents is None else latents.tolist(),
                noise_scale = noise_scale,
            )
        )
        rows = torch.full((batch_size, 3, 2), float(frames[0]))
        mask = torch.full((batch_size, 3, 1), float(generator))
        return rows, mask, rows.clone(), None


def test_per_row_conditions_give_each_row_its_own_start_frame_and_generator():
    import torch

    runner = _Runner()
    original = runner.prepare_latents
    with video_batch.per_row_ltx25_conditions(runner, [10, 20, 30]):
        out = runner.prepare_latents(
            conditions = [_Condition(10, strength = 0.7)],
            batch_size = 3,
            num_frames = 9,
            noise_scale = 0.9,
            generator = [1, 2, 3],
            latents = torch.tensor([[0.0], [1.0], [2.0]]),
        )
    assert [s["frames"] for s in runner.seen] == [[10], [20], [30]]
    assert [s["generator"] for s in runner.seen] == [1, 2, 3]
    assert [s["batch_size"] for s in runner.seen] == [1, 1, 1]
    assert [s["latents"] for s in runner.seen] == [[[0.0]], [[1.0]], [[2.0]]]
    # The stage's strength and every other argument pass through untouched.
    assert {s["strength"][0] for s in runner.seen} == {0.7}
    assert {s["noise_scale"] for s in runner.seen} == {0.9}
    latents, mask, clean, coords = out
    assert latents[:, 0, 0].tolist() == [10.0, 20.0, 30.0]
    assert mask[:, 0, 0].tolist() == [1.0, 2.0, 3.0]
    assert clean.shape == latents.shape and coords is None
    # Restored on exit.
    assert runner.prepare_latents == original and "prepare_latents" not in runner.__dict__


@pytest.mark.parametrize(
    "call",
    [
        dict(conditions = [_Condition(1)], batch_size = 3, generator = [1, 2]),
        dict(conditions = [_Condition(1)], batch_size = 2, generator = [1, 2]),
        dict(conditions = [_Condition(1)], batch_size = 3, generator = 1),
        dict(conditions = [_Condition(1, index = 8)], batch_size = 3, generator = [1, 2, 3]),
        dict(conditions = None, batch_size = 3, generator = [1, 2, 3]),
    ],
    ids = ["generators", "rows", "one_generator", "keyframe", "no_condition"],
)
def test_per_row_conditions_refuse_a_call_they_cannot_split(call):
    runner = _Runner()
    with video_batch.per_row_ltx25_conditions(runner, [1, 2, 3]):
        with pytest.raises(video_batch.BatchDoesNotFit):
            runner.prepare_latents(**call)
    assert runner.seen == []


def test_one_start_frame_leaves_prepare_latents_alone():
    runner = _Runner()
    original = runner.prepare_latents
    with video_batch.per_row_ltx25_conditions(runner, [1]):
        assert runner.prepare_latents == original


def test_a_dev_render_never_batches_start_frames():
    from core.inference import video_ltx25
    with pytest.raises(video_batch.BatchDoesNotFit):
        video_ltx25._render(object(), {"width": 64, "height": 64}, dev = True, image = [1, 2])


# ---- which clips batch -----------------------------------------------------------------------


def test_auto_keeps_ltx25_first_frame_clips_alone_until_opted_in(monkeypatch):
    frame = object()
    monkeypatch.delenv(video_batch.ENV, raising = False)
    monkeypatch.delenv(video_batch.LTX25_I2V_ENV, raising = False)
    assert not video_batch.first_frame_batches("ltx-2.5")
    assert video_batch.request_decline_reason(first_frame = frame, family = "ltx-2.5")
    assert video_batch.request_decline_reason(family = "ltx-2.5") is None
    assert video_batch.first_frame_batches("wan2.2-ti2v-5b")
    for on in ("1", "on", "true"):
        monkeypatch.setenv(video_batch.LTX25_I2V_ENV, on)
        assert video_batch.first_frame_batches("ltx-2.5")
        assert video_batch.request_decline_reason(first_frame = frame, family = "ltx-2.5") is None
    monkeypatch.delenv(video_batch.LTX25_I2V_ENV)
    monkeypatch.setenv(video_batch.ENV, "force")
    assert video_batch.first_frame_batches("ltx-2.5")
    # An explicit 0 wins over force.
    monkeypatch.setenv(video_batch.LTX25_I2V_ENV, "0")
    assert not video_batch.first_frame_batches("ltx-2.5")


def test_ltx25_first_frame_clips_batch_when_opted_in_unless_switched_off(monkeypatch):
    frame = object()
    monkeypatch.delenv(video_batch.ENV, raising = False)
    monkeypatch.setenv(video_batch.LTX25_I2V_ENV, "1")
    assert video_batch.first_frame_batches("ltx-2.5")
    assert video_batch.request_decline_reason(first_frame = frame, family = "ltx-2.5") is None
    for off in ("0", "off", "false"):
        monkeypatch.setenv(video_batch.LTX25_I2V_ENV, off)
        assert not video_batch.first_frame_batches("ltx-2.5")
        assert video_batch.request_decline_reason(first_frame = frame, family = "ltx-2.5")
        # Text-to-video LTX-2.5 and Wan first-frame clips are not this switch's.
        assert video_batch.request_decline_reason(family = "ltx-2.5") is None
        assert video_batch.first_frame_batches("wan2.2-ti2v-5b")
    monkeypatch.setenv(video_batch.LTX25_I2V_ENV, "1")
    assert video_batch.first_frame_batches("ltx-2.5")
    assert not video_batch.first_frame_batches("wan2.2-t2v-a14b")


def test_a_resident_compiled_load_keeps_first_frame_clips_alone(monkeypatch):
    state = types.SimpleNamespace(family = types.SimpleNamespace(name = "ltx-2.5"))
    monkeypatch.setattr(video_batch, "resident_compiled", lambda s: True)
    assert video_batch.first_frame_load_decline(state)
    monkeypatch.setattr(video_batch, "resident_compiled", lambda s: False)
    assert video_batch.first_frame_load_decline(state) is None
    wan = types.SimpleNamespace(family = types.SimpleNamespace(name = "wan2.2-ti2v-5b"))
    assert video_batch.first_frame_load_decline(wan) is None


def test_the_queue_hands_ltx25_first_frame_clips_to_a_first_frame_head(monkeypatch):
    import test_video_batch as wan_base

    monkeypatch.delenv(video_batch.ENV, raising = False)
    monkeypatch.delenv(video_batch.LTX25_I2V_ENV, raising = False)
    entries = []
    for name, frame in (("h", RED), ("i", BLUE), ("t", None)):
        entry, routes = wan_base._entry(name, name, first_frame = frame)
        entry.clip_key = ("ltx-2.5", 768, 512, 121)
        entries.append(entry)
    head, image, text = entries
    monkeypatch.setattr(video_batch, "admitted_rows", lambda family, waiting, state = None: waiting)
    # Auto: no first-frame batch until opted in.
    assert routes._batch_mates(head, [head, image, text]) == []
    monkeypatch.setenv(video_batch.LTX25_I2V_ENV, "1")
    assert routes._batch_mates(head, [head, image, text]) == [image]
    assert routes._batch_mates(text, [text, image]) == []
    monkeypatch.setenv(video_batch.LTX25_I2V_ENV, "0")
    assert routes._batch_mates(head, [head, image]) == []
    # Text-to-video clips still batch under the switch.
    other_text, _ = wan_base._entry("u", "u")
    other_text.clip_key = text.clip_key
    assert routes._batch_mates(text, [text, other_text]) == [other_text]
