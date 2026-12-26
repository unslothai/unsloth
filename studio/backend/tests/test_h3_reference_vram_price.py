# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A MiniMax-H3 reference clip leaves the denoiser room for the references: they are rows of its sequence like the clip
itself, and a 1080p reference video has 2.8 times the rows of the default clip."""

import base64
import dataclasses
import io
import os
import sys

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, os.path.dirname(__file__))

import core.inference.video as v  # noqa: E402
from core.inference import diffusion_memory  # noqa: E402
from core.inference import video_minimax_h3 as vmh3  # noqa: E402
from core.inference import video_minimax_h3_residency as residency_mod  # noqa: E402
from test_h3_released_host_floor import BLOCK, GB, TOP, _on_card, _Residency  # noqa: E402
from test_h3_video_carve_out_host_ram import _Admitted  # noqa: E402
from test_video_backend import fake_runtime  # noqa: E402,F401

SWITCH = "UNSLOTH_H3_REFERENCE_VRAM_PRICE"
# Allocated bytes per packed row, INT8, from #20206's peaks (0.029 to 0.030 GB per million pixel-frames).
ROW_GB = 100e3 / 1e9
# (latent frames, blocks of the conditioner) of a clip
LATENTS = {124: (37, 6), 243: (72, 11)}


@pytest.fixture(autouse = True)
def _plain(monkeypatch):
    monkeypatch.delenv(SWITCH, raising = False)
    monkeypatch.setattr(diffusion_memory, "_torch_is_rocm", lambda torch: False)


def _video(
    n,
    size = (1344, 768),
    seconds = 0,
):
    sound = np.zeros((32000 * seconds, 2), np.float32) if seconds else None
    return ([Image.new("RGB", size)] * n, sound, 32000)


def _refs(**kw):
    return vmh3.MiniMaxH3References(**{k: tuple(x) for k, x in kw.items()})


class _Encoder:
    """The text encoder's share: it takes what the whole denoiser leaves (RTX 5090: 2.2 GB for the default clip)."""

    held = 0

    def resident_bytes(self):
        return self.held

    def plan(self, left):
        return left

    def shrink(self, n):
        self.held = min(self.held, n)

    def grow(self, n):
        self.held = n

    def report(self, *_a, **_k):
        pass


def _plan(
    monkeypatch,
    references = None,
    frames = 124,
    usable_gb = 24.8,
    residency = None,
    **request,
):
    """``generate`` up to its last memory check: (blocks kept on the card, GB left beside them)."""
    if residency is None:
        residency = _Residency(on_card = 39)
        residency.te_share = _Encoder()
    residency.moves.clear()

    def checked(*_a, **_k):
        if residency.moves:
            raise _Admitted

    backend = _on_card(monkeypatch, residency, usable_gb)
    backend._state = dataclasses.replace(backend._state, h3_task = "ref2va")
    with monkeypatch.context() as m:
        m.setattr(vmh3, "h3_host_ram_shortfall", checked)
        if references is not None:
            m.setattr(
                v.VideoBackend, "_resolve_references", staticmethod(lambda *a, **k: references)
            )
        with pytest.raises(_Admitted):
            backend.generate(
                prompt = "a fox", steps = 2, width = 864, height = 480, num_frames = frames, **request
            )
    return residency.n, usable_gb - residency.device_bytes() / GB


@pytest.mark.parametrize("usable_gb", [24.8, 33.2])  # RTX 3090 / 4090, RTX 5090
@pytest.mark.parametrize("frames, videos", [(124, 2), (243, 1)])
def test_reference_videos_find_room_on_the_card(
    fake_runtime, monkeypatch, usable_gb, frames, videos
):
    refs = _refs(videos = [_video(frames)] * videos)
    kept, room = _plan(monkeypatch, refs, frames, usable_gb)
    latents, blocks = LATENTS[frames]
    rows = latents * 27 * 15 + videos * (latents + blocks) * 42 * 24
    # beside the rows, the block that is running streams through the card
    assert room >= rows * ROW_GB + BLOCK / GB
    assert kept > 0


def test_an_uploaded_video_is_priced_through_the_real_decode(fake_runtime, monkeypatch):
    av = pytest.importorskip("av")
    buffer = io.BytesIO()
    with av.open(buffer, "w", format = "mp4") as out:
        stream = out.add_stream("mpeg4", rate = 24)
        context = stream.codec_context
        context.width, context.height, context.pix_fmt = 1280, 720, "yuv420p"
        picture = av.VideoFrame.from_ndarray(np.zeros((720, 1280, 3), np.uint8), format = "rgb24")
        for _ in range(60):
            out.mux(stream.encode(picture))
        out.mux(stream.encode())
    blob = base64.b64encode(buffer.getvalue()).decode()
    # two 2.5 s clips at 1280x736: 23,000 rows on top of the default clip's 15,000
    kept, _ = _plan(monkeypatch, reference_videos = [{"video": blob}] * 2)
    assert 30 <= kept < 39


def test_a_clip_without_pictures_keeps_its_plan(fake_runtime, monkeypatch):
    assert _plan(monkeypatch, _refs())[0] == 39  # the RTX 3090's log for the default clip
    # small stills barely count
    stills = _refs(images = [Image.new("RGB", (640, 640))])
    assert _plan(monkeypatch, stills)[0] in (38, 39)


def test_the_switch_restores_the_old_plan(fake_runtime, monkeypatch):
    refs = _refs(videos = [_video(124)] * 2)
    assert _plan(monkeypatch, refs)[0] < 39
    monkeypatch.setenv(SWITCH, "0")
    assert _plan(monkeypatch, refs)[0] == 39


def test_frames_the_encoders_drop_do_not_refuse_a_clip(fake_runtime, monkeypatch):
    """Of 120 and of 121 frames both encoders read the same first 107."""

    def plan(n):
        refs = _refs(videos = [_video(n)] * 3)
        return _plan(monkeypatch, refs, usable_gb = 15.5, residency = _Residency(on_card = 17))

    assert plan(121) == plan(120)
    with pytest.raises(RuntimeError, match = "with these references"):
        plan(124)  # the next length both read in full


def test_references_no_card_of_this_size_can_hold_are_refused_first(fake_runtime, monkeypatch):
    refs = _refs(videos = [_video(124)] * 2)
    with pytest.raises(
        RuntimeError,
        match = r"864x480 at 124 frames with these references \(fewer or shorter ones need less\); 12\.0 GB is available",
    ):
        _plan(monkeypatch, refs, usable_gb = 12.0)


def test_the_message_names_the_references_only_when_they_are_the_reason(fake_runtime, monkeypatch):
    still = _refs(images = [Image.new("RGB", (640, 640))])
    with pytest.raises(RuntimeError, match = r"for 864x480 at 124 frames; 8\.0 GB is available"):
        _plan(monkeypatch, still, usable_gb = 8.0)


def test_the_blocks_come_back_for_the_next_clip_in_the_queue(fake_runtime, monkeypatch):
    residency = _Residency(on_card = 39)
    residency.te_share = _Encoder()
    still = _refs(images = [Image.new("RGB", (640, 640))])
    videos = _refs(videos = [_video(124)] * 2)
    kept = [_plan(monkeypatch, r, residency = residency)[0] for r in (still, videos, still)]
    assert kept[1] < kept[0] == kept[2]


def test_only_the_denoise_carries_the_references():
    def need(volume, **kw):
        return residency_mod.h3_phase_need_gb(
            864, 480, 124, te_streamed_gb = 3.0, reference_volume = volume, **kw
        )

    assert need(10.0) == need(0.0)  # below what the decode asks for anyway
    assert need(300.0) > need(0.0)
    # only what cannot fit is refused; the plan keeps the usual slack
    assert need(300.0, fragmentation = False) < need(300.0) - residency_mod.H3_PHASE_OVERHEAD_GB


def test_a_clip_that_may_just_fit_streams_every_block_instead_of_being_refused(
    fake_runtime, monkeypatch
):
    kept, _ = _plan(monkeypatch, _refs(videos = [_video(192)]), 192, usable_gb = 12.0)
    assert kept == 0


@pytest.mark.parametrize(
    "size, refs",
    [
        ((864, 480, 124), dict(videos = [_video(100, (128, 96))])),
        ((864, 480, 124), dict(videos = [_video(121, (128, 96))])),
        ((864, 480, 124), dict(videos = [_video(124, (640, 352))])),
        ((864, 480, 124), dict(videos = [_video(60, (640, 352), seconds = 4)] * 2)),
        ((864, 480, 243), dict(videos = [_video(243, (352, 640))])),
        (
            (864, 480, 124),
            dict(images = [Image.new("RGB", (2048, 2048)), Image.new("RGB", (640, 608))]),
        ),
    ],
)
def test_the_rows_are_those_of_the_pipelines_own_layout(size, refs):
    torch = pytest.importorskip("torch")
    recipe = pytest.importorskip("test_h3_reference_recipe")
    from diffusers.modular_pipelines import PipelineState
    from diffusers.modular_pipelines.minimax_h3.before_denoise import (
        MiniMaxH3Ref2VAPrepareLayoutStep as Layout,
    )

    references = _refs(**refs)
    pipe, state = recipe._pipeline(), PipelineState()
    for key, value in (
        ("references", vmh3.h3_diffusers_references(references)),
        ("width", size[0]),
        ("height", size[1]),
        ("num_frames", size[2]),
    ):
        state.set(key, value)
    _, state = recipe._find(pipe, "MiniMaxH3Ref2VASetupStep")(pipe, state)
    used = state.get("normalized_references")
    _, images, blocks, stamps = recipe._gather(pipe, used)
    text = sum(images) + sum(n * len(t) for n, t in zip(blocks, stamps))
    pictures, sounds = [], []
    for ref in used:
        if ref.kind == "video":
            n, h, w = ref.frames.shape[:3]
            pictures.append(
                torch.empty(1, 24, (n - 5) // 17 * 5 + 2, h // 16, w // 16, device = "meta")
            )
        elif ref.kind == "image":
            w, h = ref.image.size
            pictures.append(torch.empty(1, 24, 1, h // 16, w // 16, device = "meta"))
        if ref.has_audio:
            sounds.append(torch.empty(2 * -(-ref.audio.shape[-1] // 800), 32, device = "meta"))

    def rows(tags, *conditions):
        return Layout.build_ref2va_packed_sequence(
            tags, *conditions, 37, 30, 54, 207, (1, 2, 2), 2, 2, 0
        )[0].shape[0]

    added = rows(torch.ones(text), used, pictures, sounds) - rows(torch.ones(0), [], [], [])
    assert vmh3.h3_reference_rows(references, size[2]) == pytest.approx(added, rel = 0.02)
