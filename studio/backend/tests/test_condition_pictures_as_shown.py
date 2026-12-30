# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import io
import struct

import pytest

np = pytest.importorskip("numpy")
Image = pytest.importorskip("PIL.Image")

from core.inference import diffusion_mask, mcp_images  # noqa: E402


def _clip(matrix, frames = 30):
    """24 fps, dark, with a light mark in the stored top left corner."""
    av = pytest.importorskip("av")
    picture = np.full((352, 640, 3), 20, np.uint8)
    picture[:96, :96] = 230
    buf = io.BytesIO()
    with av.open(buf, "w", format = "mp4") as out:
        stream = out.add_stream("mpeg4", rate = 24)
        stream.width, stream.height, stream.pix_fmt = 640, 352, "yuv420p"
        for _ in range(frames):
            out.mux(stream.encode(av.VideoFrame.from_ndarray(picture, format = "rgb24")))
        out.mux(stream.encode())
    clip = bytearray(buf.getvalue())
    a, b, c, d = (value * 0x10000 for value in matrix)
    at = clip.index(b"tkhd") + 4 + 40
    clip[at : at + 36] = struct.pack(">9i", a, b, 0, c, d, 0, 0, 0, 0x40000000)
    return bytes(clip)


def _lit_corner(image):
    pixels = np.asarray(image.convert("L"))
    corners = {
        "top left": pixels[8, 8],
        "top right": pixels[8, -8],
        "bottom left": pixels[-8, 8],
        "bottom right": pixels[-8, -8],
    }
    return max(corners, key = corners.get)


@pytest.mark.parametrize(
    "matrix,corner",
    [((-1, 0, 0, 1), "top left"), ((-1, 0, 0, -1), "bottom right"), ((1, 0, 0, 1), "top left")],
    ids = ["mirrored", "turned", "plain"],
)
def test_a_mirrored_clip_is_not_read_upside_down(matrix, corner):
    from core.inference import video_cosmos3
    from core.inference import video_minimax_h3 as h3

    blob = _clip(matrix, frames = 60)
    frames, _, _ = h3.decode_h3_reference_video(blob, decode_audio = False)
    assert _lit_corner(frames[0]) == corner
    kept = video_cosmos3.decode_continuation_clip(blob, keep = "first", fps = 24, count = 5)
    assert _lit_corner(kept[0]) == corner


def _subject(
    alpha,
    color = (240, 240, 240),
    size = (64, 64),
):
    image = Image.new("RGBA", size, (0, 0, 0, 0))
    image.paste((*color, alpha), (16, 16, 48, 48))
    return image


def test_a_faint_light_subject_gets_the_dark_backdrop_of_the_solid_one():
    for alpha in (1, 3, 64, 255):
        assert mcp_images.flatten_background(_subject(alpha)) == (0, 0, 0), alpha
        assert mcp_images.flatten_background(_subject(alpha, (10, 10, 10))) == (255, 255, 255)
    assert mcp_images.flatten_background(_subject(0)) is False


def test_the_backdrop_does_not_depend_on_the_colour_profile():
    ImageCms = pytest.importorskip("PIL.ImageCms")
    try:
        linear = ImageCms.createProfile("sRGB")
    except ImportError:
        pytest.skip("Pillow without LittleCMS")
    # Swapping the red and blue primaries turns this blue into red, which is lighter.
    data = bytearray(ImageCms.ImageCmsProfile(linear).tobytes())
    tags = {}
    for i in range(struct.unpack_from(">I", data, 128)[0]):
        at = 132 + 12 * i
        tags[bytes(data[at : at + 4])] = at
    r, b = tags[b"rXYZ"], tags[b"bXYZ"]
    data[r + 4 : r + 12], data[b + 4 : b + 12] = data[b + 4 : b + 12], data[r + 4 : r + 12]
    tagged = _subject(255, (90, 90, 255))
    assert mcp_images.flatten_background(tagged) == (255, 255, 255)
    tagged.info["icc_profile"] = bytes(data)
    from core.inference.image_color import condition_srgb

    shown = condition_srgb(tagged)
    assert shown.getpixel((32, 32))[0] > 200, "the profile was not applied"
    shown.info.pop("icc_profile", None)
    assert mcp_images.flatten_background(tagged) == mcp_images.flatten_background(shown)


def test_a_tagged_picture_survives_a_pillow_without_littlecms(monkeypatch):
    ImageCms = pytest.importorskip("PIL.ImageCms")
    from core.inference.image_color import condition_srgb

    def missing(*_a, **_k):
        raise ModuleNotFoundError("No module named 'PIL._imagingcms'")

    monkeypatch.setattr(ImageCms, "createProfile", missing)
    image = Image.new("RGB", (8, 8), (1, 2, 3))
    image.info["icc_profile"] = b"x"
    assert condition_srgb(image) is image


def test_a_thin_masked_line_survives_beside_a_larger_area():
    mask = Image.new("L", (2048, 2048), 0)
    mask.paste(255, (1400, 700, 1600, 900))
    picture = Image.new("RGB", mask.size)
    _, without = diffusion_mask.klein_crop_inputs(picture, mask, blurred = False)
    expected = mask.resize((1024, 1024), Image.NEAREST)
    assert without.tobytes() == expected.tobytes(), "a plain mask changed"
    mask.paste(255, (300, 64, 301, 1960))
    _, small = diffusion_mask.klein_crop_inputs(picture, mask, blurred = False)
    assert small.getpixel((150, 400)) == 255
    assert small.getpixel((750, 400)) == 255
    assert small.getbbox()[0] == 150
