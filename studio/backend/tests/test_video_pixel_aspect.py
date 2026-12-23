# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Clips with non-square pixels (DV, HDV, AVCHD, DVD) are read in the shape a player shows."""

from __future__ import annotations

import io
import struct
from fractions import Fraction
from types import SimpleNamespace

import pytest

np = pytest.importorskip("numpy")
av = pytest.importorskip("av")
Image = pytest.importorskip("PIL.Image")

from core.inference import video_gallery, video_restyle  # noqa: E402
from core.inference import video_minimax_h3 as VM  # noqa: E402
from core.inference.video_color import HDR_TO_SDR_ENV  # noqa: E402
from core.inference.video_cosmos3 import decode_continuation_clip  # noqa: E402
from core.inference.video_frames import PIXEL_ASPECT_ENV, pixel_aspect, square_pixels  # noqa: E402
from core.rag.media import _video_items  # noqa: E402

W, H = 360, 288
_FIT_FRAME = video_restyle.fit_frame
WIDE, NARROW = Fraction(4, 3), Fraction(8, 9)


@pytest.fixture(autouse = True)
def _clean_env(monkeypatch):
    monkeypatch.delenv(PIXEL_ASPECT_ENV, raising = False)
    monkeypatch.setattr(video_restyle, "fit_frame", lambda image, *a, **k: image)


def _clip(
    path,
    aspect = None,
    container = "mp4",
    turn = False,
    audio = False,
    frames = 60,
    hdr = False,
):
    """A dark clip with a bright disc that is round on screen: stored narrower or wider by the pixel aspect."""
    y, x = np.mgrid[:H, :W]
    disc = ((x - W / 2) * float(aspect or 1)) ** 2 + (y - H / 2) ** 2 < 100**2
    picture = np.where(disc[..., None], 220, 30).astype(np.uint8).repeat(3, axis = 2)
    with av.open(str(path), "w", format = container) as out:
        stream = out.add_stream("libx264", rate = 24, options = {"crf": "8", "preset": "ultrafast"})
        stream.width, stream.height, stream.pix_fmt = W, H, "yuv420p"
        if aspect is not None:
            stream.codec_context.sample_aspect_ratio = aspect
        if hdr:  # BT.2020 primaries, HLG
            stream.codec_context.color_primaries, stream.codec_context.color_trc = 9, 18
        sound = out.add_stream("aac", rate = 32000, layout = "stereo") if audio else None
        for _ in range(frames):
            out.mux(stream.encode(av.VideoFrame.from_ndarray(picture, format = "rgb24")))
        out.mux(stream.encode())
        if sound is not None:
            tone = av.AudioFrame.from_ndarray(
                np.full((2, 32000), 0.1, np.float32), format = "fltp", layout = "stereo"
            )
            tone.sample_rate = 32000
            out.mux(sound.encode(tone))
            out.mux(sound.encode())
    if turn:
        # A quarter turn as phones store it: the video track's display matrix, 40 bytes into tkhd's body.
        blob = bytearray(path.read_bytes())
        at = blob.index(b"tkhd") + 4 + 40
        blob[at : at + 36] = struct.pack(">9i", 0, 1 << 16, 0, -1 << 16, 0, 0, H << 16, 0, 1 << 30)
        path.write_bytes(bytes(blob))
    return path


def _training_frame(path):
    from core.training.diffusion_h3_clips import decode_clip
    from core.training.diffusion_h3_trainer import _dataset_canvas

    width, height = _dataset_canvas(str(path), 256)
    return decode_clip(path, num_frames = 1, width = width, height = height)[0][0]


_READERS = {
    "h3_reference": lambda p: VM.decode_h3_reference_video(p.read_bytes(), decode_audio = False)[0][
        0
    ],
    "restyle": lambda p: video_restyle.frames_from_video(p.read_bytes(), limit = 1)[0],
    "continuation": lambda p: decode_continuation_clip(
        p.read_bytes(), keep = "first", fps = 24, count = 1
    )[0],
    "h3_training": _training_frame,
    "rag": lambda p: Image.open(io.BytesIO(_video_items(str(p), "clip")[0].jpeg)),
    "thumbnail": lambda p: Image.open(io.BytesIO(video_gallery.first_frame_webp(p))),
}


def _pixels(image):
    return np.asarray(image.convert("RGB") if hasattr(image, "convert") else image)


def _disc_shape(image) -> float:
    bright = _pixels(image)[..., 0] > 125
    return bright.any(axis = 0).sum() / bright.any(axis = 1).sum()


@pytest.mark.parametrize("aspect", [WIDE, NARROW])
@pytest.mark.parametrize("turn", [False, True])
@pytest.mark.parametrize("hdr", [False, True])
@pytest.mark.parametrize("reader", _READERS)
def test_a_round_disc_stays_round(tmp_path, monkeypatch, reader, hdr, aspect, turn):
    read = _READERS[reader]
    path = _clip(tmp_path / "c.mp4", aspect, turn = turn, hdr = hdr, audio = reader == "h3_training")
    image = read(path)
    # H3 snaps its frame to 32 px, up to 6% on a frame this small
    assert abs(_disc_shape(image) - 1) < (0.07 if reader == "h3_reference" else 0.03)
    height, width = _pixels(image).shape[:2]
    assert (width < height) == turn
    monkeypatch.setenv(HDR_TO_SDR_ENV, "0")
    unconverted = _pixels(read(path))
    assert unconverted.shape == _pixels(image).shape
    assert np.array_equal(unconverted, _pixels(image)) != hdr


@pytest.mark.parametrize("aspect", [None, Fraction(1), Fraction(404, 405)])
@pytest.mark.parametrize("reader", _READERS)
def test_square_pixels_are_untouched(tmp_path, monkeypatch, reader, aspect):
    read = _READERS[reader]
    path = _clip(tmp_path / "c.mp4", aspect, audio = reader == "h3_training")
    now = _pixels(read(path))
    monkeypatch.setenv(PIXEL_ASPECT_ENV, "0")
    np.testing.assert_array_equal(now, _pixels(read(path)))


def test_cached_training_latents_follow_the_pixel_aspect(tmp_path, monkeypatch):
    """A clip cached squeezed is encoded again; entries of square clips stay valid."""
    from core.training.diffusion_h3_trainer import _h3_clip_key
    from core.training.diffusion_train_extras import PersistentConditioningCache

    cache = PersistentConditioningCache(str(tmp_path / "cache"), "h3", 256)

    def keys(aspect):
        path = _clip(tmp_path / "c.mp4", aspect, frames = 2)
        monkeypatch.delenv(PIXEL_ASPECT_ENV, raising = False)
        now = _h3_clip_key(cache, path, 256, 256, 1, 1)
        monkeypatch.setenv(PIXEL_ASPECT_ENV, "0")
        return now, _h3_clip_key(cache, path, 256, 256, 1, 1)

    wide, wide_stored = keys(WIDE)
    square, square_stored = keys(None)
    assert wide and wide != wide_stored
    assert square and square == square_stored


@pytest.mark.parametrize("container", ["mp4", "matroska"])
@pytest.mark.parametrize("trim", [{}, {"trim_start_seconds": 0.25, "trim_end_seconds": 2.25}])
@pytest.mark.parametrize("timestamps", [True, False])
def test_every_h3_reference_path_keeps_the_shape(
    tmp_path, monkeypatch, container, trim, timestamps
):
    if not timestamps:

        def unavailable(*_args, **_kwargs):
            raise VM._H3MediaTimestampsUnavailable

        monkeypatch.setattr(VM, "_decode_h3_video_by_timestamp", unavailable)
    blob = _clip(tmp_path / "c", WIDE, container).read_bytes()
    frames, _, _ = VM.decode_h3_reference_video(blob, decode_audio = False, **trim)
    assert {frame.size for frame in frames} == {VM.h3_reference_frame_size(480, 288)}


@pytest.mark.parametrize("ratio", [None, 0, Fraction(0, 1), Fraction(1, 1000), Fraction(9, 1)])
def test_broken_tags_count_as_square(ratio):
    stream = SimpleNamespace(sample_aspect_ratio = ratio)
    image = Image.new("RGB", (64, 48))
    assert pixel_aspect(stream) == 1.0 and square_pixels(image, stream) is image


def test_a_large_frame_loses_height_instead_of_growing():
    wide = square_pixels(Image.new("RGB", (4096, 900)), SimpleNamespace(sample_aspect_ratio = 3.0))
    assert wide.size == (4096, 300)


@pytest.mark.parametrize("size", [(720, 576), (720, 480), (1440, 1080), (1024, 576), (576, 720)])
def test_restyle_fits_camcorder_and_dvd_sizes(size):
    fitted = _FIT_FRAME(Image.new("RGB", size, (9, 90, 200)))
    assert fitted.size == (video_restyle.WIDTH, video_restyle.HEIGHT)


def test_studio_clips_have_square_pixels(tmp_path):
    """Gallery GIF, WebM and frame PNG read only Studio's own clips, so they need no correction."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("diffusers.utils.export_utils")
    from core.inference.video_encode import encode_x264

    path = tmp_path / "own.mp4"
    assert encode_x264(torch.zeros(4, 96, 160, 3, dtype = torch.uint8), 24, str(path))
    with av.open(str(path)) as container:
        assert pixel_aspect(container.streams.video[0]) == 1.0
