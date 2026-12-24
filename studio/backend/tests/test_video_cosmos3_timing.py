# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import io

import numpy as np
import pytest

from core.inference import video_cosmos3 as cosmos
from core.inference import video_restyle as restyle


def _clip(
    rate,
    count,
    container,
    tail = 1,
    pts = None,
):
    av = pytest.importorskip("av")
    buf = io.BytesIO()
    codec = "libvpx-vp9" if container == "webm" else "libx264"
    if codec not in av.codecs_available:
        pytest.skip(f"PyAV lacks {codec}")
    with av.open(buf, "w", format = container) as dst:
        stream = dst.add_stream(codec, rate = rate)
        stream.width, stream.height, stream.pix_fmt = 64, 48, "yuv420p"
        stream.codec_context.thread_count = 1
        stream.options = {"lossless": "1"} if container == "webm" else {"qp": "0", "bf": "0"}

        def write(packets):
            for packet in packets:
                if tail != 1 and packet.pts == (pts[-1] if pts else count - 1):
                    packet.duration = tail
                dst.mux(packet)

        for i in range(count):
            pixels = np.full((48, 64, 3), 16 * i, np.uint8)
            frame = av.VideoFrame.from_ndarray(pixels, format = "rgb24")
            frame.pts = pts[i] if pts else i
            write(stream.encode(frame))
        write(stream.encode())
    return buf.getvalue()


def _indexes(frames):
    return [round(f.getpixel((0, 0))[0] / 16) for f in frames]


@pytest.mark.parametrize("container", ["matroska", "webm", "mp4"])
@pytest.mark.parametrize("rate", [24, 30])
def test_cosmos3_same_rate_preserves_each_picture(monkeypatch, container, rate):
    monkeypatch.delenv("UNSLOTH_COSMOS3_FRAME_TIMING", raising = False)
    data = _clip(rate, 13, container)
    assert _indexes(restyle.frames_from_video(data, fps = rate)) == list(range(13))
    for keep, start in (("first", 0), ("last", 8)):
        frames = cosmos.decode_continuation_clip(data, keep = keep, fps = rate, count = 5)
        assert _indexes(frames) == list(range(start, start + 5))


@pytest.mark.parametrize("container", ["matroska", "webm"])
def test_cosmos3_snaps_pictures_after_a_dropped_frame(monkeypatch, container):
    monkeypatch.delenv("UNSLOTH_COSMOS3_FRAME_TIMING", raising = False)
    data = _clip(30, 10, container, pts = [0, 1, 2, 6, 7, 8, 9, 10, 11, 12])
    assert _indexes(restyle.frames_from_video(data)) == [0, 1, 2, 2, 2, 2, 3, 4, 5, 6, 7, 8, 9]
    frames = cosmos.decode_continuation_clip(data, keep = "last", fps = 30, count = 5)
    assert _indexes(frames) == [5, 6, 7, 8, 9]


@pytest.mark.parametrize("container", ["matroska", "webm"])
@pytest.mark.parametrize("offset", [1, 2, 5])
def test_cosmos3_snaps_a_clip_that_starts_after_zero(monkeypatch, container, offset):
    monkeypatch.delenv("UNSLOTH_COSMOS3_FRAME_TIMING", raising = False)
    data = _clip(30, 13, container, pts = [i + offset for i in range(13)])
    assert _indexes(restyle.frames_from_video(data)) == list(range(13))
    frames = cosmos.decode_continuation_clip(data, keep = "last", fps = 30, count = 5)
    assert _indexes(frames) == list(range(8, 13))


def test_cosmos3_keeps_a_long_final_picture(monkeypatch):
    monkeypatch.delenv("UNSLOTH_COSMOS3_FRAME_TIMING", raising = False)
    if not hasattr(pytest.importorskip("av").VideoFrame, "duration"):
        pytest.skip("This PyAV does not expose frame duration")
    data = _clip(30, 6, "mp4", tail = 9)
    frames = restyle.frames_from_video(data)
    assert _indexes(frames) == list(range(5)) + [5] * 9
    assert restyle.snap_frame_count(len(frames)) == 13
    held = cosmos.decode_continuation_clip(data, keep = "last", fps = 30, count = 5)
    assert _indexes(held) == [5] * 5
    monkeypatch.setenv("UNSLOTH_COSMOS3_FRAME_TIMING", "0")
    assert restyle.snap_frame_count(len(restyle.frames_from_video(data))) == 5


def test_cosmos3_does_not_round_a_late_picture_to_the_output_grid():
    from fractions import Fraction
    from types import SimpleNamespace

    from core.inference.video_cosmos3_timing import frame_interval

    frame = SimpleNamespace(time_base = Fraction(1, 1000), duration = None)
    assert frame_interval(frame, 0.043, 24) == (0.043, 1 / 24)
    assert frame_interval(frame, 0.125, 24) == (0.125, 1 / 24)
