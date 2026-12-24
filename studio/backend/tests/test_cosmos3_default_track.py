# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import io

import numpy as np
import pytest

from core.inference import video_cosmos3 as cosmos
from core.inference import video_restyle as restyle


@pytest.mark.parametrize(
    "kind,default", [("mp4", 0), ("mp4", 1), ("matroska", 1), ("matroska", None)]
)
def test_cosmos3_default_picture_track(monkeypatch, kind, default):
    av = pytest.importorskip("av")
    if not hasattr(av.stream, "Disposition"):
        pytest.skip("This PyAV does not expose the default track flag")
    monkeypatch.delenv("UNSLOTH_COSMOS3_DEFAULT_VIDEO_TRACK", raising = False)
    buf = io.BytesIO()
    with av.open(buf, "w", format = kind) as dst:
        tracks = [dst.add_stream("libx264", rate = 30) for _ in range(2)]
        for i, track in enumerate(tracks):
            track.width, track.height, track.pix_fmt = 128, 64, "yuv420p"
            track.codec_context.thread_count = 1
            track.disposition = av.stream.Disposition.default.value if i == default else 0
        for i, track in enumerate(tracks):
            pixels = np.zeros((64, 128, 3), dtype = np.uint8)
            pixels[:, : 32 + 40 * i, i] = 225
            for _ in range(5):
                for packet in track.encode(av.VideoFrame.from_ndarray(pixels, format = "rgb24")):
                    dst.mux(packet)
            for packet in track.encode():
                dst.mux(packet)
    blob = buf.getvalue()

    def choices():
        for frames in (
            restyle.frames_from_video(blob),
            cosmos.decode_continuation_clip(blob, keep = "last", fps = 30, count = 5),
        ):
            assert len(frames) == 5
            yield int(np.asarray(frames[0]).sum(axis = (0, 1)).argmax())

    assert list(choices()) == [default or 0] * 2
    monkeypatch.setenv("UNSLOTH_COSMOS3_DEFAULT_VIDEO_TRACK", "0")
    assert list(choices()) == [0, 0]
