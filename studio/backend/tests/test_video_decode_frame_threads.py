# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import hashlib
import io
import random
import types

import pytest

av = pytest.importorskip("av")
np = pytest.importorskip("numpy")
pytest.importorskip("PIL")

from core.inference import (
    video_cosmos3,
    video_frames,
    video_gallery,
    video_minimax_h3,
    video_restyle,
)

FPS = 24
FRAMES = 60


@pytest.fixture(scope = "module")
def clip_bytes(tmp_path_factory):
    rng = np.random.default_rng(0)
    base = rng.integers(0, 256, (24, 40, 3), dtype = np.uint8)
    # faststart rewrites the file, which a BytesIO cannot do
    path = tmp_path_factory.mktemp("clip") / "clip.mp4"
    with av.open(str(path), "w", options = {"movflags": "faststart"}) as out:
        stream = out.add_stream("libx264", rate = FPS)
        stream.width, stream.height, stream.pix_fmt = 320, 192, "yuv420p"
        stream.options = {"bf": "3", "g": "30", "threads": "1"}
        audio = out.add_stream("aac", rate = 48000, layout = "mono")
        for i in range(FRAMES):
            image = np.kron(np.roll(base, i, axis = 1), np.ones((8, 8, 1), np.uint8))
            image = np.ascontiguousarray(image)
            for packet in stream.encode(av.VideoFrame.from_ndarray(image, format = "rgb24")):
                out.mux(packet)
        for packet in stream.encode():
            out.mux(packet)
        tone = np.sin(np.arange(1024) / 20)[None].astype(np.float32)
        for i in range(FRAMES * 48000 // FPS // 1024):
            frame = av.AudioFrame.from_ndarray(tone, format = "fltp", layout = "mono")
            frame.sample_rate, frame.pts = 48000, i * 1024
            for packet in audio.encode(frame):
                out.mux(packet)
        for packet in audio.encode():
            out.mux(packet)
    return path.read_bytes()


@pytest.fixture
def opened(monkeypatch):
    monkeypatch.setattr("utils.cpu_threads._usable_cpus", lambda: 32)
    real, codecs = av.open, []

    def record(*args, **kwargs):
        container = real(*args, **kwargs)
        if isinstance(container, av.container.InputContainer):
            codecs.append(container.streams.video[0].codec_context)
        return container

    monkeypatch.setattr(av, "open", record)
    return codecs


def _webm(blob, tmp_path):
    source, dest = tmp_path / "in.mp4", tmp_path / "out.webm"
    source.write_bytes(blob)
    video_gallery._transcode_webm(source, dest)
    with av.open(str(dest)) as src:
        return [frame.to_ndarray(format = "rgb24") for frame in src.decode(video = 0)]


def _last_png(blob, tmp_path):
    source = tmp_path / "in.mp4"
    source.write_bytes(blob)
    return video_gallery.frame_png(source, "last")


def _rag(blob, tmp_path):
    from core.rag import media

    source = tmp_path / "in.mp4"
    source.write_bytes(blob)
    return [(item.text, item.jpeg) for item in media.items(str(source), "clip")]


def _training_clip(blob, tmp_path):
    from core.training.diffusion_h3_clips import decode_clip

    source = tmp_path / "in.mp4"
    source.write_bytes(blob)
    return list(decode_clip(source, num_frames = 40, width = 320, height = 192))


SITES = {
    "h3_reference": lambda blob, _tmp: video_minimax_h3.decode_h3_reference_video(blob)[0],
    "h3_reference_trim": lambda blob, _tmp: video_minimax_h3.decode_h3_reference_video(
        blob, trim_start_seconds = 0.4, trim_end_seconds = 2.4
    )[0],
    "restyle": lambda blob, _tmp: video_restyle.frames_from_video(blob),
    "continuation": lambda blob, _tmp: video_cosmos3.decode_continuation_clip(
        blob, keep = "last", fps = FPS, count = 5
    ),
    "webm": _webm,
    "last_frame": _last_png,
    "rag": _rag,
    "training_clip": _training_clip,
}


def _digest(value) -> str:
    if isinstance(value, (list, tuple)):
        return hashlib.md5("".join(_digest(v) for v in value).encode()).hexdigest()
    if hasattr(value, "tobytes"):
        value = value.tobytes()
    return hashlib.md5(value if isinstance(value, bytes) else str(value).encode()).hexdigest()


def _outcome(site, blob, tmp_path):
    try:
        return _digest(SITES[site](blob, tmp_path))
    except Exception as exc:  # noqa: BLE001 -- the refusal is what is compared
        return type(exc).__name__, str(exc)


@pytest.mark.parametrize("site", SITES)
def test_decodes_with_capped_frame_threads(site, clip_bytes, opened, tmp_path):
    SITES[site](clip_bytes, tmp_path)
    threaded = [c for c in opened if "FRAME" in str(c.thread_type) or "AUTO" in str(c.thread_type)]
    assert threaded
    assert {c.thread_count for c in threaded} == {8}


@pytest.mark.parametrize("site", SITES)
def test_same_result_as_the_plain_decode(site, clip_bytes, monkeypatch, tmp_path):
    monkeypatch.setattr("utils.cpu_threads._usable_cpus", lambda: 4)
    threaded = _outcome(site, clip_bytes, tmp_path)
    monkeypatch.setenv(video_frames.DECODE_THREADS_ENV, "0")
    assert isinstance(threaded, str)
    assert threaded == _outcome(site, clip_bytes, tmp_path)


def _damaged(blob: bytes, kind: str) -> bytes:
    if kind == "truncated":
        return blob[: int(len(blob) * 0.6)]
    out, rng = bytearray(blob), random.Random(kind)
    for _ in range(6):
        at = rng.randrange(int(len(blob) * 0.3), int(len(blob) * 0.9))
        out[at : at + 16] = bytes(rng.randrange(256) for _ in range(16))
    return bytes(out)


KINDS = ["truncated", "corrupt-a", "corrupt-b", "corrupt-c"]


def _verdict(site, blob, tmp_path):
    """The refusal, or the frame count: damaged-clip pixels may differ with frame threads, so they are not compared."""
    try:
        value = SITES[site](blob, tmp_path)
    except Exception as exc:  # noqa: BLE001 -- the refusal is what is compared
        return type(exc).__name__, str(exc)
    return len(value) if isinstance(value, (list, tuple)) else type(value)


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("site", SITES)
def test_damaged_clip_is_taken_or_refused_as_before(site, kind, clip_bytes, monkeypatch, tmp_path):
    monkeypatch.setattr("utils.cpu_threads._usable_cpus", lambda: 4)
    blob = _damaged(clip_bytes, kind)
    threaded = _verdict(site, blob, tmp_path)
    monkeypatch.setenv(video_frames.DECODE_THREADS_ENV, "0")
    assert threaded == _verdict(site, blob, tmp_path)


@pytest.mark.parametrize("kind", KINDS)
def test_damaged_clip_is_decoded_again_without_frame_threads(kind, clip_bytes, opened, tmp_path):
    _verdict("restyle", _damaged(clip_bytes, kind), tmp_path)
    assert ["SLICE" in str(codec.thread_type) for codec in opened] == [False, True]


def test_stop_is_not_answered_with_a_second_decode(clip_bytes, opened):
    calls = []

    def stop():
        calls.append(1)
        if len(calls) == 3:
            raise RuntimeError("stopped")

    token = video_minimax_h3.reference_start_check.set(stop)
    try:
        with pytest.raises(RuntimeError, match = "stopped"):
            video_minimax_h3.decode_h3_reference_video(clip_bytes)
    finally:
        video_minimax_h3.reference_start_check.reset(token)
    assert len(calls) == 3
    assert len(opened) == 1


@pytest.mark.parametrize("cpus,switch", [(1, "1"), (32, "0")])
def test_one_cpu_or_the_switch_keeps_the_plain_decode(
    cpus, switch, clip_bytes, opened, monkeypatch
):
    monkeypatch.setattr("utils.cpu_threads._usable_cpus", lambda: cpus)
    monkeypatch.setenv(video_frames.DECODE_THREADS_ENV, switch)
    video_restyle.frames_from_video(clip_bytes)
    assert ["SLICE" in str(codec.thread_type) for codec in opened] == [True]


def _stream_time_seek(blob):
    """A transport stream seek can land between two keyframes."""

    @video_frames.frame_threads_first
    def run():
        with av.open(io.BytesIO(blob)) as src:
            stream = src.streams.video[0]
            src.seek(int(stream.start_time + 1.7 / stream.time_base), stream = stream)
            return [
                (f.pts, f.to_ndarray().tobytes()) for f in video_frames.decoded_frames(src, stream)
            ]

    return run()


def test_a_read_from_between_keyframes_is_the_plain_one(clip_bytes, opened, monkeypatch):
    out = io.BytesIO()
    with av.open(io.BytesIO(clip_bytes)) as src, av.open(out, "w", format = "mpegts") as dst:
        stream = dst.add_stream("libx264", rate = FPS)
        stream.width, stream.height, stream.pix_fmt = 320, 192, "yuv420p"
        stream.options = {"bf": "2", "g": "200", "threads": "1"}
        for frame in src.decode(video = 0):
            for packet in stream.encode(frame):
                dst.mux(packet)
        for packet in stream.encode():
            dst.mux(packet)
    opened.clear()
    threaded = _stream_time_seek(out.getvalue())
    assert "SLICE" in str(opened[-1].thread_type)
    monkeypatch.setenv(video_frames.DECODE_THREADS_ENV, "0")
    assert threaded == _stream_time_seek(out.getvalue())


@pytest.mark.parametrize("site", ["restyle", "continuation", "h3_reference", "last_frame"])
def test_a_cut_clip_gives_the_same_pixels(site, clip_bytes, monkeypatch, tmp_path):
    monkeypatch.setattr("utils.cpu_threads._usable_cpus", lambda: 4)
    blob = _damaged(clip_bytes, "truncated")
    threaded = _outcome(site, blob, tmp_path)
    monkeypatch.setenv(video_frames.DECODE_THREADS_ENV, "0")
    assert threaded == _outcome(site, blob, tmp_path)


def test_a_file_that_breaks_off_still_gives_the_frames_before_the_break(clip_bytes, opened):
    @video_frames.frame_threads_first
    def first_frames(count):
        with av.open(io.BytesIO(clip_bytes)) as src:

            def demux(stream):
                for number, packet in enumerate(src.demux(stream)):
                    if number == 20:
                        raise OSError("read error")
                    yield packet

            broken = types.SimpleNamespace(
                demux = demux, decode = lambda s: (f for p in demux(s) for f in p.decode())
            )
            frames = []
            for frame in video_frames.decoded_frames(broken, src.streams.video[0]):
                frames.append(frame.pts)
                if len(frames) == count:
                    break
            return frames

    assert len(first_frames(15)) == 15
    assert len(opened) == 2


def test_an_8k_clip_keeps_the_plain_decode(clip_bytes, opened, monkeypatch):
    monkeypatch.setattr(video_frames, "_DECODE_THREADS_MAX_PIXELS", 320 * 192 - 1)
    video_restyle.frames_from_video(clip_bytes)
    assert ["SLICE" in str(codec.thread_type) for codec in opened] == [True]


@pytest.mark.parametrize("name,threads", [("h264", 8), ("vp9", 8), ("hevc", 0), ("av1", 0)])
def test_only_codecs_that_report_their_damage_get_frame_threads(name, threads, opened):
    codec = types.SimpleNamespace(
        name = name, is_open = False, width = 320, height = 192, options = {}, thread_count = 0
    )
    packet = types.SimpleNamespace(
        stream = types.SimpleNamespace(codec_context = codec),
        is_keyframe = True,
        size = 1,
        pts = 0,
        decode = lambda: [],
    )
    video_frames.frame_threads_first(lambda: list(video_frames.packet_frames(packet)))()
    assert codec.thread_count == threads


def test_a_stream_without_a_decoder_keeps_its_own_refusal():
    def refuse():
        raise av.error.DecoderNotFoundError(1, "Decoder not found")

    packet = types.SimpleNamespace(stream = types.SimpleNamespace(codec_context = None), decode = refuse)
    with pytest.raises(av.error.DecoderNotFoundError):
        video_frames.frame_threads_first(lambda: list(video_frames.packet_frames(packet)))()
