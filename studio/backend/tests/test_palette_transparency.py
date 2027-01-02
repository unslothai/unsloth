# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Pillow 13.1 opens a palette PNG with an RGBA palette and no "transparency" in image.info."""

from __future__ import annotations

import base64
import io

import pytest

Image = pytest.importorskip("PIL.Image")

from utils.image_files import has_transparency

_CLEAR, _INK = (5, 5), (100, 40)


def _palette_png() -> bytes:
    image = Image.new("RGBA", (200, 80), (0, 0, 0, 0))
    image.paste((0, 0, 0, 255), (60, 20, 140, 60))
    buf = io.BytesIO()
    image.quantize(colors = 4).save(buf, format = "PNG")
    return buf.getvalue()


def _opened(data: bytes):
    image = Image.open(io.BytesIO(data))
    assert image.mode == "P"
    return image


def _is_ink_on_white(image) -> bool:
    seen = image.convert("RGB")
    return min(seen.getpixel(_CLEAR)) > 245 and max(seen.getpixel(_INK)) < 10


def _alpha(data: bytes) -> tuple[int, int]:
    image = Image.open(io.BytesIO(data)).convert("RGBA")
    x, y = image.width / 200, image.height / 80
    return tuple(image.getpixel((int(px * x), int(py * y)))[3] for px, py in (_CLEAR, _INK))


def test_has_transparency_knows_every_way_a_picture_carries_it():
    assert has_transparency(_opened(_palette_png()))
    for mode in ("RGBA", "LA", "PA"):
        assert has_transparency(Image.new(mode, (2, 2)))
    for mode in ("RGB", "L", "P", "1", "I;16", "CMYK"):
        assert not has_transparency(Image.new(mode, (2, 2)))
    for mode, key in (("RGB", (0, 0, 0)), ("L", 0), ("P", 0)):
        buf = io.BytesIO()
        Image.new(mode, (2, 2)).save(buf, format = "PNG", transparency = key)
        assert has_transparency(Image.open(io.BytesIO(buf.getvalue())))
    buf = io.BytesIO()
    Image.new("RGB", (8, 8), (1, 2, 3)).quantize(colors = 4).save(buf, format = "PNG")
    assert not has_transparency(_opened(buf.getvalue()))


def test_chat_and_image_models_see_it_on_white():
    from core.inference.mcp_images import flattened_rgb
    assert _is_ink_on_white(flattened_rgb(_opened(_palette_png())))


def test_an_image_edit_keeps_the_transparent_source():
    from core.inference.diffusion import decode_b64_image, picture_to_keep

    data = base64.b64encode(_palette_png()).decode()
    flat = decode_b64_image(data)
    kept = picture_to_keep(data, flat)
    assert kept.mode == "RGBA"
    assert (kept.getpixel(_CLEAR)[3], kept.getpixel(_INK)[3]) == (0, 255)


def test_a_flux3_prompt_reference_lies_on_white():
    from core.inference.flux3_prompt_upsampler import prepare_reference
    sent = Image.open(io.BytesIO(prepare_reference(_opened(_palette_png()), 1)))
    assert _is_ink_on_white(sent.resize((200, 80)))


def test_a_hosted_video_frame_lies_on_white():
    from core.inference.hosted_videos import _frame_jpeg
    frame = _frame_jpeg(base64.b64encode(_palette_png()).decode())
    assert _is_ink_on_white(Image.open(io.BytesIO(frame)))


def test_a_library_thumbnail_stays_transparent(tmp_path):
    from core.library import _image_thumbnail

    path = tmp_path / "picture.png"
    path.write_bytes(_palette_png())
    assert _alpha(_image_thumbnail(path)) == (0, 255)


def test_a_gallery_thumbnail_stays_transparent(tmp_path):
    from core.inference.image_gallery import thumbnail

    path = tmp_path / "picture.png"
    path.write_bytes(_palette_png())
    assert _alpha(thumbnail(path, 100)) == (0, 255)


def test_a_dataset_preview_stays_transparent():
    from hub.services.datasets.formatting import _serialize_pil_image

    preview = _serialize_pil_image(_opened(_palette_png()))
    assert preview["mime"] == "image/png"
    assert _alpha(base64.b64decode(preview["data"])) == (0, 255)


def test_a_training_picture_keeps_its_transparency():
    from utils.datasets.training_pictures import open_training_picture
    kept = open_training_picture(io.BytesIO(_palette_png()))
    assert kept.convert("RGBA").getpixel(_CLEAR)[3] == 0
