# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import base64
from io import BytesIO

import pytest
from PIL import Image

from models.inference import ImageUrl


def _image_b64(fmt: str) -> str:
    buf = BytesIO()
    Image.new("RGB", (2, 2), (1, 2, 3)).save(buf, format = fmt)
    return base64.b64encode(buf.getvalue()).decode("ascii")


@pytest.mark.parametrize(
    ("fmt", "mime"),
    [("PNG", "image/png"), ("JPEG", "image/jpeg"), ("WEBP", "image/webp")],
)
def test_a_bare_base64_image_becomes_a_data_url(fmt, mime):
    payload = _image_b64(fmt)
    assert ImageUrl(url = payload).url == f"data:{mime};base64,{payload}"


@pytest.mark.parametrize(
    "url",
    ["https://images.example/cat.png", "data:image/jpeg;base64,/9j/4AAQ", "cat.png", "short"],
)
def test_urls_and_data_urls_are_left_alone(url):
    assert ImageUrl(url = url).url == url


@pytest.mark.parametrize("payload", ["R0lGODlhAQABAAAAACw=", "A===BBBBCCCCDDDDEEEE"])
def test_an_unrecognised_or_malformed_head_falls_back_to_png(payload):
    assert ImageUrl(url = payload).url == "data:image/png;base64," + payload


def _png_ending_in(tail: bytes) -> bytes:
    buf = BytesIO()
    Image.new("RGB", (2, 2), (1, 2, 3)).save(buf, format = "PNG")
    raw = buf.getvalue()
    # Bytes after IEND are ignored; align so `tail` encodes to its own base64 quantum.
    return raw + b"\0" * (-len(raw) % 3) + tail


@pytest.mark.parametrize(
    ("raw", "encode"),
    [
        (_png_ending_in(b"\xfb\xff\xbf"), lambda raw: base64.urlsafe_b64encode(raw).decode()),
        (_png_ending_in(b"\x01"), lambda raw: base64.b64encode(raw).decode().rstrip("=")),
    ],
    ids = ["urlsafe", "unpadded"],
)
def test_urlsafe_and_unpadded_payloads_decode_to_the_original_bytes(raw, encode):
    url = ImageUrl(url = encode(raw)).url
    assert url.startswith("data:image/png;base64,")
    # Every Studio decoder reads the payload with plain base64.b64decode.
    assert base64.b64decode(url.partition(",")[2]) == raw
