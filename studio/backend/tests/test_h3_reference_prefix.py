# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from types import SimpleNamespace

import pytest


@pytest.mark.parametrize("requested,count", [(None, 124), (125, 141), (345, 345)])
def test_h3_reference_prefix(monkeypatch, requested, count):
    import weakref
    from core.inference import video
    from core.inference.video_minimax_h3 import MiniMaxH3References

    class Frame:
        pass

    audio = object()
    pipe = SimpleNamespace(fps = 24, vae_frames_per_chunk = 17, vae_latents_per_chunk = 5)
    state = SimpleNamespace(
        family = video.detect_video_family("", "minimax-h3"), engine = "diffusers", pipe = pipe
    )
    refs = MiniMaxH3References(
        images = (object(),),
        videos = (([Frame() for _ in range(360)], audio, 32000), ([Frame()] * 48, None, None)),
        audios = ((audio, 32000),),
    )
    last = weakref.ref(refs.videos[0][0][-1])
    original = refs.videos[0][0][:count]
    for obj, name, value in (
        (state, "engine", "sd_cpp"),
        (pipe, "fps", 25),
        (pipe, "vae_frames_per_chunk", 16),
        (pipe, "vae_latents_per_chunk", 4),
    ):
        with monkeypatch.context() as m:
            m.setattr(obj, name, value)
            assert video._h3_reference_prefix(state, refs, requested) is refs
    trimmed = video._h3_reference_prefix(state, refs, requested)
    assert trimmed.videos[0] == (original, audio, 32000)
    assert trimmed.images is refs.images and trimmed.audios is refs.audios
    assert trimmed.videos[1] == refs.videos[1] and len(refs.videos[0][0]) == 360
    del refs
    assert last() is None


def _encoded_clip(
    fps,
    seconds = 15.0,
    size = (160, 96),
):
    import io

    av = pytest.importorskip("av")
    np = pytest.importorskip("numpy")
    buf = io.BytesIO()
    with av.open(buf, mode = "w", format = "mp4") as out:
        stream = out.add_stream("libx264", rate = fps)
        stream.width, stream.height = size
        stream.pix_fmt = "yuv420p"
        for index in range(int(seconds * fps)):
            # Every source frame distinct, so a wrong prefix changes the pixels.
            pixels = np.zeros((size[1], size[0], 3), dtype = np.uint8)
            pixels[..., 0] = index % 251
            pixels[:, : 1 + index % size[0], 1] = 200
            frame = av.VideoFrame.from_ndarray(pixels, format = "rgb24")
            for packet in stream.encode(frame):
                out.mux(packet)
        for packet in stream.encode():
            out.mux(packet)
    return buf.getvalue()


@pytest.mark.parametrize("source_fps", [24, 12])
def test_h3_reference_prefix_matches_the_setup_frames(source_fps):
    """The prefix must normalize to the same pixels the full decoded list does, for every lattice count."""
    pytest.importorskip("diffusers.modular_pipelines.minimax_h3")
    import numpy as np
    from diffusers.modular_pipelines.minimax_h3.before_encoder import MiniMaxH3Ref2VASetupStep

    from core.inference import video
    from core.inference.video_minimax_h3 import (
        H3_FPS,
        MiniMaxH3References,
        _h3_sized_reference_setup_class,
        decode_h3_reference_video,
    )

    frames, _, _ = decode_h3_reference_video(_encoded_clip(source_fps), decode_audio = False)
    assert len(frames) == 360
    # A 12 fps source reaches the 24 fps clock with every picture held twice.
    distinct = len({frame.tobytes() for frame in frames})
    assert distinct == (360 if source_fps == 24 else 180)
    pipe = SimpleNamespace(fps = H3_FPS, vae_frames_per_chunk = 17, vae_latents_per_chunk = 5)
    state = SimpleNamespace(
        family = video.detect_video_family("", "minimax-h3"), engine = "diffusers", pipe = pipe
    )
    refs = MiniMaxH3References(videos = ((frames, None, None),))
    sized = _h3_sized_reference_setup_class(MiniMaxH3Ref2VASetupStep)
    step = sized.__new__(sized)
    for requested in (None, 124, 125, 200, 345, 400):
        trimmed = video._h3_reference_prefix(state, refs, requested)
        kept = trimmed.videos[0][0]
        count = video.snap_num_frames(state.family, requested or 124)
        assert len(kept) == count < len(frames)
        canvas = (32, 768, 1344 * 768, float(H3_FPS))
        step.__dict__["_studio_own_frames"] = {id(frames), id(kept)}
        full_own = step._normalize_video_condition(frames, float(H3_FPS), count, *canvas)
        kept_own = step._normalize_video_condition(kept, float(H3_FPS), count, *canvas)
        step.__dict__["_studio_own_frames"] = set()
        full_stock = step._normalize_video_condition(frames, float(H3_FPS), count, *canvas)
        kept_stock = step._normalize_video_condition(kept, float(H3_FPS), count, *canvas)
        assert full_own.shape[0] == count
        assert np.array_equal(full_own, kept_own)
        assert np.array_equal(full_stock, kept_stock)
    assert len(refs.videos[0][0]) == 360
