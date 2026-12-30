# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import io
import struct

import numpy as np
import pytest

av = pytest.importorskip("av")
Image = pytest.importorskip("PIL.Image")

from core.inference import video_gallery, video_restyle  # noqa: E402
from core.inference.video_cosmos3 import decode_continuation_clip  # noqa: E402
from core.inference.video_minimax_h3 import h3_video_frame_rgb  # noqa: E402
from core.rag.media import _video_items  # noqa: E402

SWITCH = "UNSLOTH_VIDEO_DECODE_BT709"
_BANDS = ((255, 0, 0), (0, 255, 0), (0, 0, 255), (200, 60, 60), (230, 180, 140), (40, 120, 60))
_BAND = 32
_HEIGHT, _WIDTH = _BAND * len(_BANDS), 128
_KR_KB = {1: (0.2126, 0.0722), 6: (0.299, 0.114), 9: (0.2627, 0.0593)}
# name -> (pixel matrix, matrix tag, range tag, pix_fmt[, codec, transfer tag])
_CLIPS = {
    "bt709": (1, 1, 1, "yuv420p"),
    "bt709_full": (1, 1, 2, "yuvj420p"),
    "bt709_10bit": (1, 1, 1, "yuv420p10le"),
    "bt2020_10bit": (9, 9, 1, "yuv420p10le"),
    "bt2020_hevc_hlg": (9, 9, 1, "yuv420p10le", "libx265", 18),
    "bt2020_vp9": (9, 9, 1, "yuv420p", "libvpx-vp9", 14),
    "bt2020_full_10bit": (9, 9, 2, "yuv420p10le"),
    "bt601_full_10bit": (6, 6, 2, "yuv420p10le"),
    "untagged": (6, None, None, "yuv420p"),
    "bt601": (6, 6, 1, "yuv420p"),
    "bt601_10bit": (6, 6, 1, "yuv420p10le"),
    "bt601_full": (6, 6, 2, "yuvj420p"),
}
_CODEC_OPTIONS = {
    "libx264": {"crf": "4"},
    "libx265": {"crf": "4", "x265-params": "log-level=error"},
    "libvpx-vp9": {"lossless": "1", "cpu-used": "6"},
}
_SAME_CLIPS = ["untagged", "bt601", "bt601_10bit", "bt601_full"]
_TAGGED_CLIPS = [name for name in _CLIPS if name not in _SAME_CLIPS]


@pytest.fixture(autouse = True)
def _clean_env(monkeypatch):
    monkeypatch.delenv(SWITCH, raising = False)
    monkeypatch.setenv("UNSLOTH_VIDEO_HDR_TO_SDR", "0")
    monkeypatch.setattr(video_restyle, "fit_frame", lambda image, *a, **k: image)


def _write(
    path,
    name,
    frames = 8,
    audio = False,
):
    matrix, tag, color_range, pix_fmt, *other = _CLIPS[name]
    codec, transfer = other or ("libx264", 13 if tag == 1 else tag)
    if codec not in av.codec.codecs_available:
        pytest.skip(f"no {codec} encoder")
    kr, kb = _KR_KB[matrix]
    full, ten = color_range == 2, pix_fmt.endswith("10le")
    planes = [np.zeros((_HEIGHT, _WIDTH)), *(np.zeros((_HEIGHT // 2, _WIDTH // 2)) for _ in "uv")]
    for i, rgb in enumerate(_BANDS):
        r, g, b = (value / 255 for value in rgb)
        y = kr * r + (1 - kr - kb) * g + kb * b
        u, v = (b - y) / (2 - 2 * kb), (r - y) / (2 - 2 * kr)
        values = (
            (255 * y, 128 + 255 * u, 128 + 255 * v)
            if full
            else (16 + 219 * y, 128 + 224 * u, 128 + 224 * v)
        )
        for plane, value in zip(planes, values):
            band = plane.shape[0] // len(_BANDS)
            plane[i * band : (i + 1) * band] = value
    scale, dtype = (4, np.uint16) if ten else (1, np.uint8)
    planes = [np.clip(np.rint(p * scale), 0, 256 * scale - 1).astype(dtype) for p in planes]
    with av.open(str(path), "w", format = "mp4") as container:
        stream = container.add_stream(codec, rate = 24, options = _CODEC_OPTIONS[codec])
        stream.width, stream.height, stream.pix_fmt = _WIDTH, _HEIGHT, pix_fmt
        if tag is not None:
            context = stream.codec_context
            context.colorspace, context.color_range = tag, color_range
            context.color_primaries, context.color_trc = tag, transfer
        if audio:
            sound = container.add_stream("aac", rate = 32000, layout = "stereo")
        for _ in range(frames):
            frame = av.VideoFrame(_WIDTH, _HEIGHT, pix_fmt)
            if tag is not None:
                frame.colorspace, frame.color_range = tag, color_range
            for target, plane in zip(frame.planes, planes):
                rows = np.zeros((target.height, target.line_size // plane.itemsize), dtype)
                rows[:, : plane.shape[1]] = plane
                target.update(rows.tobytes())
            container.mux(stream.encode(frame))
        container.mux(stream.encode())
        if audio:
            tone = 0.3 * np.sin(np.arange(32000) * 0.08, dtype = np.float32)
            tone = av.AudioFrame.from_ndarray(
                np.stack([tone, tone]), format = "fltp", layout = "stereo"
            )
            tone.sample_rate = 32000
            container.mux(sound.encode(tone))
            container.mux(sound.encode())
    return path


def _training_frame(path):
    from core.training.diffusion_h3_clips import decode_clip
    frames, _waveform = decode_clip(path, num_frames = 1, width = _WIDTH, height = _HEIGHT)
    return np.asarray(frames[0])


def _h3_reference_frame(path):
    with av.open(str(path)) as container:
        return h3_video_frame_rgb(next(container.decode(video = 0)))


_READERS = {
    "thumbnail": lambda p: Image.open(io.BytesIO(video_gallery.first_frame_webp(p))),
    "frame_png": lambda p: Image.open(io.BytesIO(video_gallery.frame_png(p, "last"))),
    "gif": lambda p: next(
        video_gallery._gif_scaled_frames(p, 1, _WIDTH // 2, _HEIGHT // 2)
    ).to_ndarray(),
    "restyle": lambda p: video_restyle.frames_from_video(p.read_bytes(), limit = 1)[0],
    "continuation": lambda p: decode_continuation_clip(
        p.read_bytes(), keep = "first", fps = 24, count = 1
    )[0],
    "h3_training": _training_frame,
    "h3_reference": _h3_reference_frame,
    "rag": lambda p: Image.open(io.BytesIO(_video_items(str(p), "clip")[0].jpeg)),
}


def _pixels(image):
    return np.asarray(image.convert("RGB") if hasattr(image, "convert") else image).astype(int)


def _worst(image) -> int:
    rgb = _pixels(image)
    step = rgb.shape[0] / len(_BANDS)
    rows = [rgb[int((i + 0.5) * step), rgb.shape[1] // 2] for i in range(len(_BANDS))]
    return int(np.abs(np.stack(rows) - np.array(_BANDS)).max())


@pytest.mark.parametrize("name", _TAGGED_CLIPS)
@pytest.mark.parametrize("reader", _READERS)
def test_tagged_clips_are_read_in_their_own_colours(tmp_path, reader, name):
    path = _write(tmp_path / "clip.mp4", name, audio = reader == "h3_training")
    # thumbnail (WebP) and rag (JPEG) are lossy
    assert _worst(_READERS[reader](path)) <= (8 if reader in ("thumbnail", "rag") else 4)


@pytest.mark.parametrize("name", _SAME_CLIPS)
@pytest.mark.parametrize("reader", _READERS)
def test_clips_pyav_reads_right_keep_their_pixels(tmp_path, monkeypatch, reader, name):
    path = _write(tmp_path / "clip.mp4", name, audio = reader == "h3_training")
    now = _pixels(_READERS[reader](path))
    monkeypatch.setenv(SWITCH, "0")
    np.testing.assert_array_equal(now, _pixels(_READERS[reader](path)))


def test_a_real_h3_export_is_read_in_its_own_colours(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("diffusers.utils.export_utils")
    from core.inference.video_encode import encode_x264

    clip = np.repeat(np.array(_BANDS, np.uint8), _BAND, axis = 0)[None, :, None]
    clip = np.broadcast_to(clip, (8, _HEIGHT, _WIDTH, 3)).copy()
    path = tmp_path / "h3.mp4"
    assert encode_x264(torch.from_numpy(clip), 24, str(path), reference = True)
    assert _worst(_READERS["frame_png"](path)) <= 4


@pytest.mark.parametrize("name", ["bt709", "bt601", "untagged", "bt709_full"])
def test_webm_export_keeps_the_colour_tags(tmp_path, name):
    if "libvpx-vp9" not in av.codec.codecs_available:
        pytest.skip("no VP9 encoder")
    source, target = _write(tmp_path / "clip.mp4", name), tmp_path / "clip.webm"
    video_gallery._transcode_webm(source, target)
    with av.open(str(target)) as container:
        frame = next(container.decode(video = 0))
        context = container.streams.video[0].codec_context
        want = _CLIPS[name][1]
        assert int(frame.colorspace) == int(context.colorspace) == (2 if want is None else want)
        assert int(context.color_primaries) == (2 if want is None else want)
        # PyAV 15.1 writes yuvj sources as limited range, so they must not be labelled full
        assert name != "bt709_full" or int(context.color_range) != 2


def test_webm_export_of_an_rgb_coded_clip_stays_playable(tmp_path):
    if not {"libvpx-vp9", "libx264rgb"} <= av.codec.codecs_available:
        pytest.skip("no VP9 or RGB x264 encoder")
    source, target = tmp_path / "clip.mp4", tmp_path / "clip.webm"
    pixels = np.repeat(np.array(_BANDS, np.uint8), _BAND, axis = 0)[:, None].repeat(_WIDTH, axis = 1)
    with av.open(str(source), "w", format = "mp4") as container:
        stream = container.add_stream("libx264rgb", rate = 24, options = {"crf": "4"})
        stream.width, stream.height, stream.pix_fmt = _WIDTH, _HEIGHT, "rgb24"
        for _ in range(4):
            container.mux(stream.encode(av.VideoFrame.from_ndarray(pixels, format = "rgb24")))
        container.mux(stream.encode())
    with av.open(str(source)) as container:
        assert int(container.streams.video[0].codec_context.colorspace) == 0
    video_gallery._transcode_webm(source, target)
    with av.open(str(target)) as container:
        frames = list(container.decode(video = 0))
    assert len(frames) == 4 and int(frames[0].colorspace) != 0


def _training_keys(tmp_path, path):
    """(key now, key of the versions before the colour and mirror repairs)"""
    from core.training import diffusion_h3_trainer as h3
    from core.training.diffusion_train_extras import PersistentConditioningCache

    cache = PersistentConditioningCache(str(tmp_path / "cache"), "h3", 256)
    rate, channels = h3.H3_AUDIO_SAMPLING_RATE, h3.H3_AUDIO_CHANNELS
    fields = ("256x256", "f1", f"fps{h3.H3_FPS}", f"sr{rate}", f"ch{channels}", "a1")
    before = cache.entry_key("h3clip", h3._H3_CLIP_CACHE_VERSION, str(path), *fields)
    return h3._h3_clip_key(cache, path, 256, 256, 1, 1), before


@pytest.mark.parametrize("name", _CLIPS)
def test_training_prepares_a_clip_again_if_its_colours_were_wrong(tmp_path, monkeypatch, name):
    path = _write(tmp_path / "c.mp4", name, frames = 2)
    now, before = _training_keys(tmp_path, path)
    assert (now == before) is (name in _SAME_CLIPS)
    monkeypatch.setenv(SWITCH, "0")
    now, before = _training_keys(tmp_path, path)
    assert now == before


@pytest.mark.parametrize(
    "x, y, again", [(-1, 1, True), (-1, -1, False), (1, -1, False), (1, 1, False)]
)
def test_training_prepares_a_mirrored_clip_again(tmp_path, x, y, again):
    path = _write(tmp_path / "c.mp4", "untagged", frames = 2)
    blob = bytearray(path.read_bytes())
    at = blob.index(b"tkhd") + 4 + 40
    one = 1 << 16
    blob[at : at + 36] = struct.pack(
        ">9i", x * one, 0, 0, 0, y * one, 0, _WIDTH * one, _HEIGHT * one, 1 << 30
    )
    path.write_bytes(bytes(blob))
    now, before = _training_keys(tmp_path, path)
    assert (now != before) is again
