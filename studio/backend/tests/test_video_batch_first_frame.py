# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Batched Wan 2.2 TI2V-5B first-frame clips match their solo renders (tiny real pipeline on CPU)."""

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

import test_video_batch as base  # noqa: E402

saved = base.saved
_SHAPE = base._SHAPE


def _png(colour, pattern = 0) -> str:
    from PIL import Image

    image = Image.new("RGB", (32, 32), colour)
    for x in range(0, 32, 4):
        for y in range(pattern % 7, 32, 7):
            image.putpixel((x, y), (255 - colour[0], 255 - colour[1], 255 - colour[2]))
    buf = io.BytesIO()
    image.save(buf, format = "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


RED, BLUE, GREEN = _png((200, 30, 30)), _png((30, 30, 200), 3), _png((30, 180, 60), 5)


def _backend(monkeypatch):
    backend = base._backend(monkeypatch)
    from diffusers.pipelines.wan import pipeline_wan_i2v

    if not hasattr(pipeline_wan_i2v, "ftfy"):
        # Its prompt clean calls ftfy unguarded (the t2v pipeline checks for it); Studio's install ships ftfy.
        monkeypatch.setattr(
            pipeline_wan_i2v,
            "ftfy",
            types.SimpleNamespace(fix_text = lambda text: text),
            raising = False,
        )
    pipe = backend._state.pipe
    # Wan 2.2 TI2V-5B's model_index sets it: the first frame is a clean latent frame, no image encoder.
    pipe.register_to_config(expand_timesteps = True)
    return backend


def _solo(backend, prompt, seed, video_id, image):
    base._solo(backend, prompt, seed, video_id, first_frame = image)


def _batch(backend, rows):
    """rows: (prompt, seed, video_id, first frame); the first starts the job, the rest join it."""
    (prompt, seed, video_id, image), *rest = rows
    backend.begin_generate(
        prompt = prompt,
        seed = seed,
        video_id = video_id,
        batch_open = True,
        first_frame = image,
        **_SHAPE,
    )
    for prompt, seed, video_id, image in rest:
        backend.begin_generate(
            prompt = prompt,
            seed = seed,
            video_id = video_id,
            join = True,
            first_frame = image,
            **_SHAPE,
        )
    assert backend.seal_batch() == len(rows)
    base._wait_idle(backend)


def _watch(monkeypatch, backend):
    """Rows per denoiser call, rows per VAE encode and decode."""
    pipe = backend._state.pipe
    seen = {"forward": [], "encode": [], "decode": []}
    vae_cls = type(pipe.vae)
    real_encode, real_decode = vae_cls.encode, vae_cls.decode

    def _encode(self, x, *args, **kwargs):
        seen["encode"].append(int(x.shape[0]))
        return real_encode(self, x, *args, **kwargs)

    def _decode(self, z, *args, **kwargs):
        seen["decode"].append(int(z.shape[0]))
        return real_decode(self, z, *args, **kwargs)

    monkeypatch.setattr(vae_cls, "encode", _encode)
    monkeypatch.setattr(vae_cls, "decode", _decode)
    real_forward = type(pipe.transformer).forward

    def _forward(self, hidden_states, *args, **kwargs):
        seen["forward"].append(int(hidden_states.shape[0]))
        return real_forward(self, hidden_states, *args, **kwargs)

    monkeypatch.setattr(type(pipe.transformer), "forward", _forward)
    return seen


def test_each_batched_first_frame_clip_is_byte_identical_to_its_solo_render(monkeypatch, saved):
    backend = _backend(monkeypatch)
    _solo(backend, "a cat on a sofa", 11, "solo-cat", RED)
    _solo(backend, "a dog in the snow", 22, "solo-dog", BLUE)
    seen = _watch(monkeypatch, backend)
    _batch(
        backend,
        [("a cat on a sofa", 11, "b-cat", RED), ("a dog in the snow", 22, "b-dog", BLUE)],
    )
    cat, dog = base._frames(saved, "b-cat"), base._frames(saved, "b-dog")
    assert (cat == base._frames(saved, "solo-cat")).all()
    assert (dog == base._frames(saved, "solo-dog")).all()
    assert (cat != dog).any()
    # One denoiser call per step and guidance branch holds both clips; each first frame is encoded alone and
    # each clip decodes alone.
    assert seen["forward"] and set(seen["forward"]) == {2}
    assert seen["encode"] == [1, 1]
    assert seen["decode"] == [1, 1]
    assert saved["b-dog"][1]["conditioning"] == saved["solo-dog"][1]["conditioning"]
    assert saved["b-dog"][1]["seed"] == 22


def test_a_clips_first_frame_conditions_only_its_own_row(monkeypatch, saved):
    """Same prompts and seeds, the images swapped between the rows: each clip follows its own image."""
    backend = _backend(monkeypatch)
    _batch(backend, [("a kite", 5, "x-0", RED), ("a boat", 6, "x-1", BLUE)])
    _batch(backend, [("a kite", 5, "y-0", BLUE), ("a boat", 6, "y-1", RED)])
    assert (base._frames(saved, "x-0") != base._frames(saved, "y-0")).any()
    _solo(backend, "a kite", 5, "solo-kite-blue", BLUE)
    assert (base._frames(saved, "y-0") == base._frames(saved, "solo-kite-blue")).all()


@pytest.mark.parametrize("target_row", [0, 1, 2])
def test_a_neighbours_image_prompt_and_seed_never_change_a_clip(monkeypatch, saved, target_row):
    """Fixed execution shape (three rows); only the neighbours change."""
    backend = _backend(monkeypatch)
    target = ("a red kite over a beach", 7, RED)

    def rows(tag, neighbours):
        out = list(neighbours)
        out.insert(target_row, target)
        return [(prompt, seed, f"{tag}-{i}", image) for i, (prompt, seed, image) in enumerate(out)]

    _batch(backend, rows("x", [("a cat", 1, BLUE), ("a dog", 2, GREEN)]))
    _batch(
        backend, rows("y", [("a long winding mountain road at dusk", 99, GREEN), ("rain", 3, BLUE)])
    )
    assert (base._frames(saved, f"x-{target_row}") == base._frames(saved, f"y-{target_row}")).all()


def test_a_text_only_clip_never_joins_a_first_frame_batch(monkeypatch, saved):
    backend = _backend(monkeypatch)
    backend.begin_generate(
        prompt = "a cat", seed = 1, video_id = "h", batch_open = True, first_frame = RED, **_SHAPE
    )
    with pytest.raises(RuntimeError, match = VIDEO_GENERATION_BUSY_MSG):
        backend.begin_generate(prompt = "a dog", seed = 2, video_id = "t", join = True, **_SHAPE)
    backend.begin_generate(
        prompt = "a dog", seed = 2, video_id = "i", join = True, first_frame = BLUE, **_SHAPE
    )
    assert backend.seal_batch() == 2
    base._wait_idle(backend)
    assert {"h", "i"} <= set(saved) and "t" not in saved


def test_an_out_of_memory_first_frame_batch_renders_each_clip_with_its_own_frame(
    monkeypatch, saved
):
    backend = _backend(monkeypatch)
    _solo(backend, "a cat", 1, "solo-cat", RED)
    _solo(backend, "a dog", 2, "solo-dog", BLUE)
    import torch

    from diffusers import WanImageToVideoPipeline

    real_call = WanImageToVideoPipeline.__call__
    calls: list = []

    def _call(self, *args, **kwargs):
        calls.append(len(kwargs["prompt"]) if isinstance(kwargs["prompt"], list) else 1)
        if isinstance(kwargs["prompt"], list):
            raise torch.cuda.OutOfMemoryError("CUDA out of memory. Tried to allocate 2.00 GiB")
        return real_call(self, *args, **kwargs)

    monkeypatch.setattr(WanImageToVideoPipeline, "__call__", _call)
    _batch(backend, [("a cat", 1, "b-cat", RED), ("a dog", 2, "b-dog", BLUE)])
    assert calls == [2, 1, 1]
    assert (base._frames(saved, "b-cat") == base._frames(saved, "solo-cat")).all()
    assert (base._frames(saved, "b-dog") == base._frames(saved, "solo-dog")).all()


def test_a_first_frame_batches_only_on_the_families_that_take_one_per_clip():
    frame = object()
    assert video_batch.request_decline_reason(first_frame = frame, family = "wan2.2-ti2v-5b") is None
    for family in ("wan2.2-t2v-a14b", "ltx-2.5", None):
        assert video_batch.request_decline_reason(first_frame = frame, family = family) is not None
    # A last frame (first-last-frame) still renders alone everywhere.
    assert (
        video_batch.request_decline_reason(
            first_frame = frame, last_frame = frame, family = "wan2.2-ti2v-5b"
        )
        is not None
    )
    common = dict(
        width = 1280,
        height = 704,
        num_frames = 121,
        fps = 24,
        steps = 30,
        guidance = 5.0,
        guidance_2 = None,
        flow_shift = 5.0,
    )
    # A first-frame clip never shares a key with a text-only one; the text-only key is unchanged.
    assert video_batch.request_key(first_frame = True, **common) != video_batch.request_key(**common)
    assert video_batch.request_key(**common)[-1] is None


def test_the_queue_hands_first_frame_clips_to_a_first_frame_head(monkeypatch):
    monkeypatch.delenv(video_batch.ENV, raising = False)
    head, routes = base._entry("h", first_frame = RED)
    image, _ = base._entry("i", "b", first_frame = BLUE)
    text, _ = base._entry("t", "c")
    assert routes._batch_mates(head, [head, image, text]) == [image]
    # A text-only head never takes a first-frame clip, and the reverse.
    assert routes._batch_mates(text, [text, image]) == []
    assert routes._batch_mates(head, [head, text, image]) == []
    # Families without a per-clip first frame keep image clips alone.
    for entry in (head, image):
        entry.clip_key = ("wan2.2-t2v-a14b", 1280, 704, 121)
    assert routes._batch_mates(head, [head, image]) == []


def test_api_first_frame_clips_share_a_batch_shape(monkeypatch):
    monkeypatch.delenv(video_batch.ENV, raising = False)
    head, routes = base._entry("h", kind = "api")
    mate, _ = base._entry("m", "b", kind = "api")
    for entry, ref in ((head, RED), (mate, BLUE)):
        entry.body = types.SimpleNamespace(
            last_frame = None, reference_images = None, guidance = None, fps = None, model = None
        )
        entry.inputs = types.SimpleNamespace(reference_audios = None, decoded_images = object())
        entry.reference = ref
    assert routes._batch_mates(head, [head, mate]) == [mate]
    mate.body.last_frame = GREEN
    assert routes._batch_mates(head, [head, mate]) == []


def test_auto_keeps_wan_a14b_serial_and_force_still_batches_it(monkeypatch):
    from core.inference.video_families import detect_video_family

    monkeypatch.delenv(video_batch.ENV, raising = False)
    a14b = base._state(family = detect_video_family("Wan-AI/Wan2.2-T2V-A14B-Diffusers"))
    assert "forced" in video_batch.load_decline_reason(a14b)
    # The 5B load on the same placement still batches on Auto (on a measured card).
    monkeypatch.setattr(video_batch, "auto_card_decline", lambda state: None)
    assert video_batch.load_decline_reason(base._state()) is None
    monkeypatch.setenv(video_batch.ENV, "force")
    assert video_batch.load_decline_reason(a14b) is None


def test_auto_batches_wan_clips_only_on_the_measured_card_class(monkeypatch):
    import torch

    monkeypatch.delenv(video_batch.ENV, raising = False)
    cuda = base._state(device = "cuda:0")
    monkeypatch.setattr(torch.version, "hip", None, raising = False)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device = None: (8, 0))
    assert video_batch.auto_card_decline(cuda) is None
    assert video_batch.load_decline_reason(cuda) is None
    # An L4 (8.9): measured no faster, and its batched clips drift from their solo renders (text only too).
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device = None: (8, 9))
    assert "8.9" in video_batch.auto_card_decline(cuda)
    assert "8.9" in video_batch.load_decline_reason(cuda)
    assert video_batch.auto_card_decline(base._state(device = "cpu")) is not None
    monkeypatch.setattr(torch.version, "hip", "6.4", raising = False)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device = None: (8, 0))
    assert video_batch.auto_card_decline(cuda) is not None
    # Force batches them anywhere.
    monkeypatch.setenv(video_batch.ENV, "force")
    assert video_batch.auto_card_decline(base._state(device = "cpu")) is None
    assert video_batch.load_decline_reason(base._state(device = "cpu")) is None


def test_auto_keeps_a_first_frame_clip_alone_on_an_unmeasured_card(monkeypatch, saved):
    backend = _backend(monkeypatch)
    # The tiny load is otherwise one Auto batches (Low VRAM, eager); only the card is unmeasured (the CPU here).
    object.__setattr__(backend._state, "memory_mode", "low_vram")
    object.__setattr__(backend._state, "offload_policy", "group")
    monkeypatch.delenv(video_batch.ENV, raising = False)
    assert "measured CUDA card" in video_batch.load_decline_reason(backend._state)
    backend.begin_generate(
        prompt = "a cat", seed = 1, video_id = "h", batch_open = True, first_frame = RED, **_SHAPE
    )
    assert backend._forming is None
    with pytest.raises(RuntimeError, match = VIDEO_GENERATION_BUSY_MSG):
        backend.begin_generate(
            prompt = "a dog", seed = 2, video_id = "i", join = True, first_frame = BLUE, **_SHAPE
        )
    base._wait_idle(backend)
    assert set(saved) == {"h"}


# ---- Auto widens only where measured: TI2V-5B, sizes 2 and 4, 960x544x33 at 12 steps ------------------------


@pytest.mark.parametrize(
    "repo", ["Wan-AI/Wan2.1-T2V-1.3B-Diffusers", "Wan-AI/Wan2.1-T2V-14B-Diffusers"]
)
def test_auto_keeps_unmeasured_wan_2_1_serial_and_force_still_batches_it(repo, monkeypatch):
    from core.inference.video_families import detect_video_family

    monkeypatch.delenv(video_batch.ENV, raising = False)
    # Even on the measured card class: Wan 2.1 was never measured batched anywhere.
    monkeypatch.setattr(video_batch, "auto_card_decline", lambda state: None)
    wan21 = base._state(family = detect_video_family(repo))
    assert wan21.family.name in video_batch.WAN_FAMILIES
    assert "forced" in video_batch.load_decline_reason(wan21)
    monkeypatch.setenv(video_batch.ENV, "force")
    assert video_batch.load_decline_reason(wan21) is None


def test_auto_runs_only_the_measured_ti2v_5b_batch_sizes(monkeypatch):
    monkeypatch.delenv(video_batch.ENV, raising = False)
    state = base._state()
    assert state.family.name == "wan2.2-ti2v-5b"
    assert video_batch.auto_size_decline(state, 2) is None
    assert video_batch.auto_size_decline(state, 4) is None
    for rows in (3, 5, 8, 16):
        assert f"not {rows}" in video_batch.auto_size_decline(state, rows)
    monkeypatch.setenv(video_batch.ENV, "force")
    assert video_batch.auto_size_decline(state, 3) is None


def test_auto_batches_ti2v_5b_only_at_the_measured_shape(monkeypatch):
    from core.inference.video_families import detect_video_family

    monkeypatch.delenv(video_batch.ENV, raising = False)
    fam = base._state().family
    measured = dict(width = 960, height = 544, num_frames = 33, steps = 12)
    assert video_batch.auto_shape_decline(fam, **measured) is None
    for other in (
        dict(measured, width = 544, height = 960),  # portrait: never run
        dict(measured, width = 1280, height = 704),  # the 720p preset
        dict(measured, num_frames = 121),
        dict(measured, steps = 8),  # fewer steps than measured: the serial encode / decode weigh more
    ):
        assert "measured shape" in video_batch.auto_shape_decline(fam, **other)
    # more steps repeat the measured step; the family default is more than 12
    assert video_batch.auto_shape_decline(fam, **dict(measured, steps = 20)) is None
    assert fam.default_steps >= 12
    assert video_batch.auto_shape_decline(fam, **dict(measured, steps = None)) is None
    # LTX-2.5 has no shape gate here (its own sizes and placement gate it).
    ltx = detect_video_family("Lightricks/LTX-2.5-Diffusers")
    assert video_batch.auto_shape_decline(ltx, width = 64, height = 64, num_frames = 9, steps = 8) is None
    monkeypatch.setenv(video_batch.ENV, "force")
    assert video_batch.auto_shape_decline(fam, **dict(measured, num_frames = 121)) is None


def _auto_measured_card(monkeypatch, backend):
    monkeypatch.delenv(video_batch.ENV, raising = False)
    monkeypatch.setattr(video_batch, "auto_card_decline", lambda state: None)
    object.__setattr__(backend._state, "memory_mode", "low_vram")
    object.__setattr__(backend._state, "offload_policy", "group")
    assert video_batch.load_decline_reason(backend._state) is None


def test_auto_keeps_an_unmeasured_shape_alone_on_the_measured_card(monkeypatch, saved):
    """The tiny shape is not the measured one: on the measured card and placement the head takes no riders."""
    backend = _backend(monkeypatch)
    _auto_measured_card(monkeypatch, backend)
    backend.begin_generate(
        prompt = "a cat", seed = 1, video_id = "h", batch_open = True, first_frame = RED, **_SHAPE
    )
    assert backend._forming is None
    with pytest.raises(RuntimeError, match = VIDEO_GENERATION_BUSY_MSG):
        backend.begin_generate(
            prompt = "a dog", seed = 2, video_id = "i", join = True, first_frame = BLUE, **_SHAPE
        )
    base._wait_idle(backend)
    assert set(saved) == {"h"}


def test_auto_batches_first_frame_clips_at_a_measured_shape(monkeypatch, saved):
    """The same load batches once its shape is a measured one (the tiny shape stands in for 960x544x33 at 12)."""
    backend = _backend(monkeypatch)
    _auto_measured_card(monkeypatch, backend)
    tiny = (_SHAPE["width"], _SHAPE["height"], _SHAPE["num_frames"], _SHAPE["steps"])
    monkeypatch.setitem(video_batch.AUTO_SHAPES, "wan2.2-ti2v-5b", frozenset({tiny}))
    _batch(backend, [("a cat", 1, "h", RED), ("a dog", 2, "i", BLUE)])
    assert {"h", "i"} <= set(saved)
